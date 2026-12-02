"""Recompute the WSL thin-graph and native partial-offload pilot on the existing private evidence."""
import json
import math
import os
from pathlib import Path
import re
import numpy as np
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import verify_admission
from harpq.conditional_up import CAL_INPUT
try:
    from harpq.thin_step import verify_step,host_limit,host_outcome
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_step":raise
    from thin_step import verify_step,host_limit,host_outcome

GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
CONST="263dea4cd6de3995d568ba2ec270068aebc02622c9f92ff14d426011fe503ace"
def read(p):return json.loads(p.read_bytes())

def board(p):
    rows=[r.split(", ") for r in p.read_text().splitlines()]
    assert rows and all(u==GPU and m.isdecimal() for u,m in rows)
    return max(int(m) for _,m in rows)

def audit(d,prior,inputs,ref,host_mib=4096,*,record_verdict=False):
    assert H(inputs)==CAL_INPUT and H(prior/"audit.json")==CONST
    ids=np.fromfile(inputs,"<i8").reshape(64,64)
    records={};scopes=set();host_peaks={}
    def enter(v,label):
        assert v["gpu"]==GPU and v["scope"] not in scopes
        scopes.add(v["scope"]);verify_admission(GPU,v["idle"])
        if "envelope" in v:host_limit(str(host_mib),v["envelope"])
        else:assert host_mib==4096  # Original 4 GiB workers called cgroup(4) before allocating.
        assert label not in host_peaks and all(dict(x.split() for x in v["events"].splitlines())[k]=="0" for k in ("oom","oom_kill"))
        host_peaks[label]=v["host"]
    def pin(p):records[str(p.relative_to(d))]=H(p)
    c=read(d/"cert.json");enter(c,"cert");pin(d/"cert.json")
    assert len(c["checks"])==len(set(c["checks"]))==227 and c["payload"]==2253774848 and c["limit"]==2560<<20
    req=[];times=[];hpeaks=[];depeaks=[];exact=0;bytes_per=set()
    for b in (0,1):
        p=d/f"{b}.thin.json";v=read(p);pin(p);enter(v,f"harp.{b}")
        op=prior/f"{b}.paired.json";old=read(op)
        assert H(op)==v["old"]==read(prior/"audit.json")["receipts"][op.name]
        assert v["inputs"]==CAL_INPUT and v["block"]==b and v["limit"]==2560<<20
        assert v["opened"]==["common.pack","coupled.pack","tail.pack"]
        assert [v["startup"][k] for k in ("paid","calls")]==[182312960,67]
        assert [r["row"] for r in v["rows"]]==[4,2*b,2*b+1]
        hpeaks.append(v["host"]);depeaks.append(v["peak"])
        for i,(r,refrow) in enumerate(zip(v["rows"],old["rows"],strict=True)):
            assert (r["row"],r["warm"])==(refrow["row"],not i) and len(r["steps"])==9
            for j,(s,g) in enumerate(zip(r["steps"],refrow["steps"],strict=True)):
                bill=s["gates"][0]+s["common"][0]
                if not i:assert s["guest"]>=bill
                verify_step(s if i else dict(s,guest=bill),j,g[11:13])
                assert s["reserved"]<=v["peak"]<=v["limit"]
                exact+=1
            if i:
                req.append(sum(s["ns"] for s in r["steps"])/1e9)
                times.extend(s["ns"]/1e6 for s in r["steps"][1:])
                bytes_per.add(sum(s["guest"] for s in r["steps"]))
    assert len(bytes_per)==1 and exact==54 and len(times)==32
    hp=board(d/"board.csv");pin(d/"board.csv")
    qroot=d/"qfour"; p=qroot/"model.sha256";pin(p)
    assert p.read_text().split()[0]=="5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"
    native=[[],[]];sealed={};npks=[];nhost=[];top=[];delta=[]
    assert H(ref/"result.json")=="f2e4aa5cc32a074f416859c2a0018fe057f329677e33a7a10ff678eb1e2ef06d"
    part=ref/"part0.f32"
    assert H(part)==read(ref/"result.json")["parts"][0][1]
    gold=np.memmap(part,"<f4","r",shape=(32,64,32000))
    from hashlib import sha256
    for a in (0,1):
        for row in (range(4) if not a else range(3,-1,-1)):
            cell=qroot/f"{a}.{row}";p=cell/"receipt.json";v=read(p);enter(v,f"q4.{a}.{row}");pin(p)
            assert (v["period"],v["row"],v["ids"],v["layers"])==(a,row,CAL_INPUT,14)
            assert v["wire"]==sha256(" ".join(map(str,ids[row])).encode()).hexdigest()
            assert v["pins"]=="08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3"
            for n,k in (("board.csv","board"),("native.log","log"),("raw.f32","raw")):assert H(cell/n)==v[k]
            assert int((cell/"cold-pages").read_text())==math.ceil(4368439488/4096)
            log=(cell/"native.log").read_text()
            assert re.findall(r"offloaded (\d+)/33 layers to GPU",log)==["14"]
            ticks=[tuple(map(int,m)) for m in re.findall(r"^history_step (\d+) (\d+) (\d+)$",log,re.M)]
            assert [(p,n) for p,n,_ in ticks]==[(0,16)]+[(s,1) for s in range(16,64)] and min(n for _,_,n in ticks)>0
            assert v["ms"]==[ns/1e6 for _,_,ns in ticks[1:9]]
            native[a]+=v["ms"];nhost.append(v["host"]);npks.append(board(cell/"board.csv"))
            assert npks[-1]==v["peak"] and sealed.setdefault(row,v["raw"])==v["raw"]
            z=np.fromfile(cell/"raw.f32","<f4").reshape(64,32000);assert np.isfinite(z).all()
            if not a:
                for pos in range(15,24):
                    x,y=z[pos].astype("f8"),gold[row,pos].astype("f8");k=ids[row,pos+1]
                    top.append(x.argmax()==y.argmax())
                    delta.append((np.logaddexp.reduce(x)-x[k])-(np.logaddexp.reduce(y)-y[k]))
    verdict=host_outcome(host_peaks,host_mib)
    if not record_verdict and not verdict["all_within"]:
        raise ValueError(f"strict host envelope failed: {verdict['overshoot_bytes']}")
    result=dict(harp=dict(matches=exact,request_s=req,median_s=float(np.median(req)),decode_ms=np.quantile(times,[.5,.95]).tolist(),
                          paid_per_request=bytes_per.pop(),peak=max(depeaks),host=max(hpeaks),board=hp),
                q4=dict(decode_ms=[np.quantile(t,[.5,.95]).tolist() for t in native],board=max(npks),host=max(nhost),
                        top1=[int(sum(top)),len(top)],max_nll_difference=float(max(map(abs,delta)))),
                sampled_envelope=max(hp,max(npks))<=2560,scopes=len(scopes),receipts=records)
    if record_verdict:
        result.update(host_verdict=verdict,qualified_comparison=verdict["all_within"] and result["sampled_envelope"])
    return result


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("study","constant","inputs","native"):p.add_argument(name,type=Path)
    p.add_argument("--host-mib",type=int,choices=(1536,4096),default=4096)
    p.add_argument("--record-verdict",action="store_true",help="verify outputs and record an explicit failed host gate instead of aborting")
    args=p.parse_args()
    print(json.dumps(audit(args.study,args.constant,args.inputs,args.native,args.host_mib,record_verdict=args.record_verdict),sort_keys=True,allow_nan=False))
