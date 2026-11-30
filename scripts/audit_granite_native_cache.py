"""Independent, weight-free replay of native cache admission, exact reads and ABBA clock."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from audit_granite_rtn_cache import SLOTS
from harpq.granite_cache_replay import expected_trace
from harpq.granite_full import exact_rows
from harpq.granite_native_cache import slot_map,clock_gate
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file

ARMS=("zero","frequency2","seeded2")
PERIODS=("zero","frequency2","frequency2","zero")
PRIOR=("4b289d0253b6aab4256748652a5cdb827822b1b08da1cf4c4976a5f8b8b066f9",
       "f0bc9a449b52a40e0c9706eeb61df5d8e197154f3d4d0b13d6c1ae3986b09dc5",
       "f74dc67e301ea4485afa56b0c4413287e1e15600aedba16d0a31c8cb98f2a9ab")


def reference(w,order,tiers,enabled,*,archived=True,width=2):
    ids=np.asarray(w["ordered"]);raw,per,peak=expected_trace(ids,order,width if enabled else 0)
    if archived:require(raw==w["io"] and np.array_equal(peak,w["payload"]),"archived expert trace mismatch")
    n=len(ids);trace=np.empty((n,24,2,8,8),np.int64);sizes=np.zeros((n,2),np.int64);seen=set()
    for t in range(n):
        if t:sizes[t]=sizes[t-1]
        for l in range(24):
            for p,part in enumerate(("input","output")):
                for j,(e,d,tier,f,h) in enumerate(raw[l][p][t]):
                    prior=("disk","gpu","ram").index(tier)
                    trace[t,l,p,j]=[l,e,p,d,d,f,h,prior]
                    dest=tiers[l,e]
                    if dest and (l,e,p) not in seen:
                        seen.add((l,e,p));sizes[t,dest-1]+=projection_bill(part,3)[1]
    require(np.array_equal(sizes[-1],peak),"retained payload")
    return trace,per,sizes


def worker(d,cell,pairs,pin,exe,cr,ranks,base_peak):
    r=read(d/"period.json",pin);old=read(cr/cell/"result.json",PRIOR[ARMS.index(cell)])
    pri=ranks["seeded" if cell=="seeded2" else "frequency"];table=slot_map(pri,cell!="zero")
    log,engine,total=scope(d,r,table,pairs,exe)
    def lines(tag):return [list(map(int,v.split()[1:])) for v in log if v.startswith(tag+" ")]
    tids=[q for rep in range(pairs) for q in ((1,0) if rep%2 else (0,1))]
    require([[int(i) for i in v.split()] for v in r["inputs"]]==[old["inputs"][q] for q in tids],"wrong inputs/order")
    n=len(tids);scores=np.fromfile(d/"scores.bin","<f4").reshape(n,7,49152)
    routes=np.fromfile(d/"routes.bin","<i4").reshape(n,7,24,8)
    trace=np.loadtxt(d/"io.txt",dtype=np.int64).reshape(n,7,24,2,8,8)
    steps=np.asarray(lines("GNCACHE")).reshape(n,7,6)
    expected=[reference(w,pri,np.frombuffer(table,"u1").reshape(24,32),cell!="zero") for w in old["witness"]]
    ns=np.empty((pairs,2,7),np.int64)
    for i,q in enumerate(tids):
        w=old["witness"][q];tr,per,size=expected[q];s=steps[i]
        require(all(exact_rows(scores[i],w["logits"])) and np.array_equal(routes[i],w["ordered"]),"score or route differs")
        require(np.array_equal(trace[i],tr) and np.array_equal(size,s[:,3:5]) and
                np.all(s[:,0]==i) and np.array_equal(s[:,1],np.arange(7)) and np.all(s[:,2]>=per[:,0])
                and np.all(s[:,5]>0),"tier, bytes, allocation or time")
        ns[i//2,q]=s[:,5]
    (kernel,),=lines("GNREAD")
    require(kernel>=steps[:,:,2].sum() and engine==base_peak+steps[:,:,3].max() and
            total==base_peak+steps[:,-1,3].sum(),"allocation ledger/guest read counter")
    return dict(period=pin,scope=r["group"],engine_peak=engine,host_peak=r["peak"],guest_reads=kernel,
                payload_step=[v[2].tolist() for v in expected],file_h2d_step=[v[1].tolist() for v in expected],
                file_h2d_request=[v[1].sum(axis=0).tolist() for v in expected],
                max_guest_extra=int(max((steps[i,:,2]-expected[q][1][:,0]).max() for i,q in enumerate(tids))),
                full_score_rows=n*7,ordered_routes=n*7*24,projection_fetches=n*7*384),ns


def check_guard(probe,budget,device):
    require(device in (288,320) and probe==[[device<<20,(device*5//8)<<20,2]],"missing device guard")
    (cap,engine,total,vmm,managed,denied),=budget
    require(cap==device<<20 and 0<engine<=cap and vmm==managed==denied==0,"GPU envelope")
    return engine,total


def scope(d,r,table,pairs,exe,*,tight=False):
    host,device=(224,288) if tight else (384,320)
    require(r["rc"]==r["swap"]==0 and not r["debug"] and r["host_cap"]==host<<20 and 0<r["peak"]<=r["host_cap"]
            and (r["policy"],r["map_sha"],r["pairs"],r["exe"])==("prefix-cache",sha256(table).hexdigest(),pairs,exe)
            and all(sha256_file(d/f)==r[k] for f,k in (("native.log","log"),("routes.bin","routes"),
                        ("scores.bin","scores"),("io.txt","io"))),"worker seals or scope")
    events=dict(v.split() for v in r["events"].splitlines());require(events["oom"]==events["oom_kill"]=="0","OOM")
    log=(d/"native.log").read_text().splitlines()
    def lines(tag):return [list(map(int,v.split()[1:])) for v in log if v.startswith(tag+" ")]
    engine,total=check_guard(lines("GXPROBE"),lines("GXBUDGET"),device)
    return log,engine,total


def audit(root,pins,clock):
    cr=root.parent.parent/"rtn-cache-v1";ranks=read(cr/"ranks.json",SLOTS)
    prior=read(root.parent/"full-v1/pair.json","fc10dfd2d11da6fc66a06dff2fa5fe301443ba4c2096532f2c2b75610ce25e25")
    require(prior["pass_pair"],"previous native decoder failed")
    base=prior["workers"][0]["engine_peak"];exe=pins["build/native/cuda/harpq_granite_full"]
    cases=[(k,k,1) for k in ARMS]+([(f"p{i}",k,5) for i,k in enumerate(PERIODS)] if clock else [])
    reports={};ns=[]
    for folder,k,pairs in cases:
        r,x=worker(root/folder,k,pairs,pins[folder+"/period.json"],exe,cr,ranks,base)
        reports[folder]=r
        if pairs==5:ns.append(x[1:])
    require(len(set(r["scope"] for r in reports.values()))==len(cases),"reused scope")
    gain=all(np.all(np.asarray(reports["frequency2"]["file_h2d_request"])<reports[k]["file_h2d_request"])
             for k in ("zero","seeded2"))
    out=dict(workers=reports,traffic_pass=gain)
    if clock:
        require(gain,"not qualified for timing");out["clock"]=clock_gate(ns)
        out["clock_pass"]=all(v["pass"] for v in out["clock"])
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("ledger",type=Path);p.add_argument("--clock",action="store_true")
    a=p.parse_args();pins={n:h for h,n in (s.split() for s in a.ledger.read_text().splitlines())}
    print(json.dumps(audit(a.root,pins,a.clock),sort_keys=True,allow_nan=False))
