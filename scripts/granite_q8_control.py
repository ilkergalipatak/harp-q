"""Freeze the external Q8_0 conversion, score the registered IDs and replay raw losses."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_selected import data
from budget_scope import cgroup,save
from granite_external_run import GGUF,LIBS,RECORD
from granite_q4_control import EXE as OLD,TOOL
from granite_past_q6 import EXE as NEW
from harpq.granite_past import PAST_PINS
from harpq.granite_pressure import q8_gate
from harpq.integrity import sha256_file


def seal(a):
    import gguf
    cgroup(6);require(sha256_file(a.source)==GGUF and sha256_file(a.tool)==TOOL,"wrong converter/source")
    src,q=(gguf.GGUFReader(str(p)) for p in (a.source,a.model))
    names=lambda r:{t.name:tuple(t.shape.tolist()) for t in r.tensors}
    inv=names(q);kinds=Counter(t.tensor_type.name for t in q.tensors)
    require(len(q.tensors)==len(inv)==242 and inv==names(src) and kinds=={"Q8_0":169,"F32":73}
            and int(q.get_field("general.file_type").contents())==int(gguf.LlamaFileType.MOSTLY_Q8_0),"wrong Q8_0 recipe")
    save(a.out,dict(source=GGUF,tool=TOOL,model=sha256_file(a.model),types=dict(kinds),bytes=a.model.stat().st_size,
                    payload=sum(int(t.n_bytes) for t in q.tensors),
                    tensors={t.name:[list(inv[t.name]),t.tensor_type.name] for t in q.tensors}))
    print(sha256_file(a.out))


def records(path,rows):
    x=np.fromfile(path,RECORD).reshape(64,64)
    require(np.array_equal(x["target"],rows[:,9:]) and np.isfinite(x["loss"]).all() and
            x["loss"].min()>=0 and x["pred"].min()>=0 and x["pred"].max()<49152,"invalid target-level score")
    return x["loss"]


def score(a):
    group=cgroup(6);m=read(a.seal,a.pin)
    require((m["source"],m["tool"],m["types"])==(GGUF,TOOL,{"Q8_0":169,"F32":73}) and
            sha256_file(a.model)==m["model"] and sha256_file(a.older)==OLD and sha256_file(a.newer)==NEW and
            all(sha256_file(a.libs/k)==h for k,h in LIBS.items()) and os.environ["CUDA_VISIBLE_DEVICES"]==GPU,"unsealed runtime")
    result=dict(seal=a.pin,model=m["model"],executables=[OLD,NEW],inputs=PAST_PINS,group=group.name,gpu=GPU,layers=4,files={})
    for k,h in PAST_PINS.items():
        rows=np.asarray(read(a.inputs/(k+".json"),h)["rows"]);require(rows.shape==(64,73),"bad inputs")
        for tag,exe,width in (("legacy",a.older,0),("0",a.newer,0),("8",a.newer,8)):
            key=k+tag;out=a.out/(key+".bin");log=a.out/(key+".log")
            with out.open("xb") as f,log.open("xb") as err:
                subprocess.run([exe,a.model,"4","quality-past8" if width else "quality"],
                               input=" ".join(map(str,rows[:,8-width:].flat)).encode(),stdout=f,stderr=err,check=True,timeout=600)
            require("offloaded 4/25 layers to GPU" in log.read_text(),"wrong placement");records(out,rows)
            result["files"][key]=[sha256_file(out),sha256_file(log)]
            if tag=="0":require(result["files"][k+"legacy"][0]==result["files"][key][0],"no-prefix cross-scorer drift")
    save(a.out/"result.json",result);print(sha256_file(a.out/"result.json"))


def audit(a):
    m=read(a.root/"identity.json",a.sealpin);r=read(a.root/"scores/result.json",a.pin)
    require((m["source"],m["tool"],m["types"],r["model"],r["seal"],r["executables"],r["gpu"],r["layers"],r["inputs"])==
            (GGUF,TOOL,{"Q8_0":169,"F32":73},m["model"],a.sealpin,[OLD,NEW],GPU,4,PAST_PINS),"identity")
    require(len(m["tensors"])==242 and Counter(v[1] for v in m["tensors"].values())==m["types"],"inventory")
    pins={n:h for h,n in (s.split() for s in a.ledger.read_text().splitlines())}
    cells={}
    for k,h in PAST_PINS.items():
        rows=np.asarray(read(a.past/"inputs"/(k+".json"),h)["rows"])
        losses={}
        for tag in ("legacy","0","8"):
            key=k+tag;f=a.root/"scores"/(key+".bin");log=f.with_suffix(".log")
            require([sha256_file(f),sha256_file(log)]==r["files"][key] and "offloaded 4/25 layers to GPU" in log.read_text(),"raw score/log")
            losses[tag]=records(f,rows)
        require(r["files"][k+"legacy"][0]==r["files"][k+"0"][0],"cold records differ")
        for width in ("0","8"):
            refs=[]
            for arm in ("bf16","dynamic"):
                d=a.past/(arm+"-"+k);v=read(d/"result.json",pins[d.name+"/result.json"])
                require(v["arm"]==arm and v["panel"]==h and v["gpu"]==GPU,"wrong comparison arm")
                with data(d/("prefix"+width+".npz"),v[width]) as z:
                    require(np.array_equal(z["targets"],rows[:,9:]),"nonmatching targets");refs.append(z["loss"])
            cells[k+width]=(*refs,losses[width])
    return dict(seal=a.sealpin,scores=a.pin,model=m["model"],quality=q8_gate(cells))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="mode",required=True)
    for mode,paths in (("seal","source model tool out"),("score","model older newer libs inputs seal out"),
                       ("audit","root past ledger")):
        q=s.add_parser(mode)
        for k in paths.split():q.add_argument(k,type=Path)
        if mode=="audit":q.add_argument("sealpin")
        if mode!="seal":q.add_argument("pin")
    a=p.parse_args()
    if a.mode=="audit":print(json.dumps(audit(a),sort_keys=True,allow_nan=False))
    else:{"seal":seal,"score":score}[a.mode](a)
