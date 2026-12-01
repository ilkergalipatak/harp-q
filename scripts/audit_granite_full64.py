"""Compare the complete trained stream, paired extent traffic and both enforced budgets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_granite_native_cache import SLOTS, reference, scope
from audit_granite_pair import ledger,validate_pairs
from audit_granite_workload import CONTEXT32
from audit_marian_bands import GPU,read,require
from granite_native_period import feed_history
from granite_self_feed import verify_choices
from harpq.granite_full import exact_rows
from harpq.granite_native_cache import slot_map
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

OLD="ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336"
CERT="c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3"


def audit(d,pin):
    require(sha256_file(d/"workers.sha256")==pin,"worker roster")
    pins=ledger(d/"workers.sha256")
    require(set(pins)=={"oracle/oracle.json","input/prompts.txt",
                *(f"{b}/{f}" for b in ("tight","wide") for f in ("pilot/period.json","build/native/cuda/harpq_granite_full"))},"roster")
    for name,h in pins.items():require(sha256_file(d/name)==h,"changed "+name)
    prompts=read(d/"evidence/prompts.json",CONTEXT32)["prompts"][:2]
    order=read(d/"evidence/ranks.json",SLOTS)["frequency"]
    old=read(d/"evidence/oracle32.json",OLD);o=read(d/"oracle/oracle.json",pins["oracle/oracle.json"])
    data=(d/"input/prompts.txt").read_bytes()
    require(data=="".join(" ".join(map(str,row))+"\n" for row in prompts).encode() and
        (o["prompts"],o["policy"],o["panel"],o["old"])==(prompts,"dynamic",CONTEXT32,OLD) and len(o["rows"])==2
        and o["masks"]==sha256(bytes([3])*(2*128*24)).hexdigest(),"prompt, oracle or dynamic depth masks")
    for i,w in enumerate(o["rows"]):
        require(w["ids"]==prompts[i]+w["argmax"][15:63] and len(w["argmax"])==len(w["logits"])==64 and
            w["ids"][:32]==old["inputs"][2+i] and all(w[k][:32]==old["witness"][2+i][k] for k in ("ordered","logits")),
            "old independent prefix or greedy chain changed")
    ref=np.asarray([w["ordered"] for w in o["rows"]])
    require(ref.shape==(2,64,24,8),"reference shape")
    result={};groups=set();stop=0
    for b in ("oracle","tight","wide"):verify_admission(GPU,json.loads((d/(b+"-idle.json")).read_text()))
    for b,width in (("tight",1),("wide",2)):
        directory=d/b/"pilot";r=read(directory/"period.json",pins[b+"/pilot/period.json"])
        require(r["positions"]==64 and r["layout"]=="paired" and r["input_mode"]=="prompt-only-native"
                and r["prompt_sha"]==pins["input/prompts.txt"] and r["frame_certificate_sha256"]==CERT
                and not r.get("read_ahead"),"wrong service")
        table=slot_map(order,True,width=width);log,peak,total=scope(directory,r,table,1,
            pins[b+"/build/native/cuda/harpq_granite_full"],tight=b=="tight")
        start,end=r["interval_ns"]
        require(r["group"] not in groups and stop<=start<end,"reused or overlapping worker")
        groups.add(r["group"]);stop=end
        ids,choices=feed_history(data,log,64,49152)
        require(ids.decode().splitlines()==r["inputs"] and sha256(ids).hexdigest()==r["history_sha"],"native stream")
        scores=np.memmap(directory/"scores.bin","<f4",mode="r").reshape(2,64,49152)
        verify_choices(scores,choices)
        exact=np.array([exact_rows(s,w["logits"]) for s,w in zip(scores,o["rows"],strict=True)])
        routes=np.fromfile(directory/"routes.bin","<i4").reshape(ref.shape)
        order_match=np.all(routes==ref,axis=-1)
        history_match=np.array([list(map(int,s.split())) for s in ids.splitlines()])==[w["ids"] for w in o["rows"]]
        argmatch=np.asarray(choices)==[w["argmax"] for w in o["rows"]]
        def rows(tag):
            return np.asarray([list(map(int,line.split()[1:])) for line in log if line.startswith(tag+" ")],dtype="i8")
        steps=rows("GNCACHE").reshape(2,64,6)
        raw=np.loadtxt(directory/"io.txt",dtype="i8").reshape(2,64,24,8,2,8)
        expected=[];owned=[]
        for rout in routes:
            tr,_,sz=reference(dict(ordered=rout),order,np.frombuffer(table,"u1").reshape(24,32),True,width=width,archived=False)
            expected.append(tr);owned.append(sz)
        actual=validate_pairs(np.asarray(expected),raw,rows("GNRANGE").reshape(2,64,7))
        base=258711664+(64-7)*24*2*512*2
        require(np.array_equal(steps[:,:,3:5],owned) and np.all(steps[:,:,2]>=actual[:,:,1]) and
            np.all(steps[:,:,0]==np.arange(2)[:,None]) and np.all(steps[:,:,1]==np.arange(64)) and
            rows("GNREAD").item()>=steps[:,:,2].sum() and peak==base+steps[:,:,3].max() and
            total==base+steps[:,-1,3].sum(),"resident bytes, real KV or OS-read accounting")
        bad=np.argwhere(~exact);badroute=np.argwhere(~order_match)
        result[b]=dict(exact_scores=int(exact.sum()),ordered_layer_routes=int(order_match.sum()),
            exact_consumed_ids=int(history_match.sum()),exact_argmax=int(argmatch.sum()),
            first_score=None if not bad.size else bad[0].tolist(),first_route=None if not badroute.size else badroute[0].tolist(),
            host_peak=r["peak"],device_peak=peak,reads_file_h2d=actual.sum(axis=(0,1)).tolist())
    passed=all((v["exact_scores"],v["ordered_layer_routes"],v["exact_consumed_ids"],v["exact_argmax"])==(128,3072,128,128)
               for v in result.values())
    return dict(passed=passed,position_count=64,prompts=2,continuation_ids=96,workers=result,latency=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(audit(a.study,a.pin),sort_keys=True,allow_nan=False))
