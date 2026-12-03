"""Demand worker sees no saved masks, target errors or native GGUF. Audit is a separate process."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from middle_demand import check_reads
from middle_purchase import pick


def trial():
    import torch as t
    from screen_middle_purchase import (ACT,CAT,CENSUS,GPU,Source,calibration,cgroup,
        check_idle,digest,expand,gpu_lock,pinned,product,verify_cuda_mask,write_json)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==GPU
    cg=cgroup(4)
    rows=json.loads(pinned(Path("../census.json"),CENSUS))["records"]
    centers,flag=calibration(Path(os.environ["P"]))
    a=Path(os.environ["A"]); pins=json.loads(pinned(a/"result.json",ACT))["acts"]
    with gpu_lock(GPU), t.inference_mode():
        idle=check_idle(GPU); verify_cuda_mask(GPU)
        t.cuda.set_per_process_memory_fraction((8<<30)/t.cuda.get_device_properties(0).total_memory)
        t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
        source=Source(rows,True); masks=[]; costs=[]; changes=[]; carried=[]
        try:
            for i in range(32):
                f=a/f"{i:02}.bf16";assert digest(f)==pins[i]
                x=t.from_numpy(np.fromfile(f,"<u2",4096,offset=1024*4096*2)).cuda().view(t.bfloat16).float()[None,:]
                fl=t.from_numpy(flag[i]).cuda();mu=t.from_numpy(centers[i].copy()).cuda()
                group=[];energy=[]
                for j in range(14):
                    k=i*14+j;p=source.get(k,0);m=None if i%2 else source.get(k,1)
                    y=product(x,expand(p,mu,fl,m))
                    group.append((p,m,y));energy.append(float(y.double().square().sum()))
                chosen=pick(np.array(energy),7);delta=[None]*14
                carried.append(sum(sum(z.nbytes for z in item if z is not None) for item in group))
                for j in np.flatnonzero(chosen):
                    k=i*14+int(j);p,m,y=group[j]
                    w=(expand(p,mu,fl,source.get(k,1)) if i%2 else expand(p,mu,fl,m,source.get(k,2)))
                    delta[j]=float((product(x,w).double()-y.double()).square().sum())
                    del w
                masks.append(chosen.tolist());costs.append(energy);changes.append(delta)
                del group,p,m,y
        finally: source.close()
        trace=[[k,s] for k,s,_ in source.log];stats=check_reads(np.array(masks),trace)
        write_json("demand.json",dict(mask=masks,energy=costs,changes=changes,trace=trace,
                   stage_counts=stats,bytes=sum(v for _,_,v in source.log),carried=carried,
                   gpu=GPU,idle=idle,scope=cg.name,allocated_peak=t.cuda.max_memory_allocated(),
                   host_peak=int((cg/"memory.peak").read_text()),events=(cg/"memory.events").read_text(),
                   catalog=CAT,census=CENSUS,acts=ACT,position=1024))


def audit():
    from audit_middle_purchase import array,checked
    d=checked(Path("demand.json"),os.environ["DEMAND_PIN"])
    p=checked(Path("policy.json"),os.environ["POLICY_PIN"])
    o=checked(Path("error.json"),os.environ["ERROR_PIN"])
    assert d["position"]==1024 and o["policy"]==os.environ["POLICY_PIN"]
    assert len({v["scope"] for v in (p,o,d)})==3
    assert all(d[k]==p[k]==o[k] for k in ("catalog","acts","census","gpu"))
    a=np.array(d["mask"]);counts=check_reads(a,d["trace"])
    assert counts==d["stage_counts"]==[448,336,112] and np.array_equal(a,array("choices.npy",p["choices"])[:,1024])
    assert d["bytes"]==sum(n*s for n,s in zip(counts,(2621440,1114112,983040)))
    e=np.array(d["energy"]);v=array("scores.npy",p["scores"])[:,1024]
    delta=np.array(d["changes"],float);w=array("errors.npy",o["errors"])[:,1024]
    assert np.array_equal(pick(e,7),a) and np.array_equal(np.isfinite(delta),a)
    rel=lambda x,y:float(np.max(abs(x-y)/np.maximum(1e-12,abs(y))))
    dr,er=rel(delta[a],w[a]),rel(e,v)
    assert max(dr,er)<=.001 and d["allocated_peak"]<=8<<30 and d["host_peak"]<=4<<30
    ev=dict(l.split() for l in d["events"].splitlines());assert ev["oom"]==ev["oom_kill"]=="0"
    return dict(choices=int(a.sum()),groups=a.size,direct_bytes=d["bytes"],stages=counts,
                max_relative_energy=er,max_relative_change=dr,peak_gpu_allocated=d["allocated_peak"],
                max_carried_native_and_outputs=max(d["carried"]))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("require assertions")
    if sys.argv[1:]==["run"]:trial()
    elif sys.argv[1:]==["audit"]:print(json.dumps(audit(),sort_keys=True))
    else:raise SystemExit("run | audit")
