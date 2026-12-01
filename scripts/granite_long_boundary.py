"""Localize the long qualification failure; neither diagnostic job supplies weights to the serving worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from audit_granite_pair import ledger
from audit_marian_bands import read,require
from harpq.integrity import sha256_file

COMMON="cffd42d2237598829ea92517f316884a968ddecb85022cc6aa7aa40649ef4a1a"
SERIAL="e8d8de1879e1c7290502f3f6a03788ab08e98203c47a106d82a897355e6d8cc7"
SELECT=(7,8)  # Immediate control and first failed request; diagnostic, not a new validation panel.
OPS=("input","input_norm","context","attention","post_attention","post_attention_norm")


def boundary(ref,got):
    require(ref.shape==got.shape and ref.ndim==4 and ref.shape[2]==6 and ref.dtype==got.dtype==np.dtype("<u2"),"bad boundaries")
    bad=np.argwhere(ref!=got)
    if not len(bad):return None
    t,l,k,c=map(int,bad[0])
    return dict(pos=t,layer=l,op=OPS[k],channel=c,ref=int(ref[t,l,k,c]),native=int(got[t,l,k,c]),
                channels=int(np.count_nonzero(ref[t,l,k]!=got[t,l,k])))


def route_differences(ref,got):
    require(ref.shape==got.shape and ref.ndim==3,"bad routes")
    diff=(ref!=got).any(-1);sets=(np.sort(ref)!=np.sort(got)).any(-1)
    return dict(order_only=int((diff & ~sets).sum()),different_set=int(sets.sum()),
                first=np.argwhere(diff)[0].tolist() if diff.any() else None)


def original(d):
    require(sha256_file(d/"common.sha256")==COMMON,"original panel")
    pins=ledger(d/"common.sha256");o=read(d/"oracle/oracle.json",pins["oracle/oracle.json"])
    return o,read(d/"tight/q-serial/period.json",SERIAL),pins


def capture(d,out):
    import torch
    with torch.inference_mode():return _capture(d,out)


def _capture(d,out):
    import torch
    from granite_past_run import build_model
    from granite_selected_cal import start
    o,_,_=original(d);pr=d.parent.parent.parent;assets=pr.parent/"assets"
    start(assets);model,plans=build_model(SimpleNamespace(assets=assets,arm="dynamic",label="A",fit=pr/"rtn-mixed-v1/w6-B/result.json"))
    with (out/"boundary.bin").open("xb") as f,(out/"router.bin").open("xb") as rz:
        seen=[]
        def emit(x,target):target.write(x.detach().contiguous().view(torch.uint16).cpu().numpy().astype("<u2",copy=False).tobytes())
        def hook(l,k):
            def cb(mod,args,v):
                x=v if k%2 else args[0]
                require(x.numel()==1024 and len(seen)==l*6+k,"unexpected hook shape/order")
                emit(x,f);seen.append((l,k))
            return cb
        def router(mod,args,v):
            x=v[4];rounded=x.bfloat16()
            require(x.numel()==32 and x.dtype==torch.float32 and torch.equal(x,rounded.float()),
                    "router scores were not exact promoted BF16");emit(rounded,rz)
        for l,layer in enumerate(model.model.layers):
            for j,m in enumerate((layer.input_layernorm,layer.self_attn.o_proj,layer.post_attention_layernorm)):
                for k in (2*j,2*j+1):m.register_forward_hook(hook(l,k))
            layer.block_sparse_moe.router.register_forward_hook(router)
        for i in SELECT:
            w=o["rows"][i];kv=None
            for p,t in enumerate(w["ids"]):
                seen.clear();z=model(input_ids=torch.tensor([[t]],device="cuda"),past_key_values=kv,use_cache=True)
                kv=z.past_key_values;s=z.logits[0,0].float().cpu().numpy()
                require(len(seen)==144 and sha256(s.astype("<f4").tobytes()).hexdigest()==w["logits"][p] and
                    [a.routes[-1][0].tolist() for a in plans]==w["ordered"][p],"hooks altered oracle outputs")
    require((out/"router.bin").stat().st_size==2*64*24*32*2,"incomplete router capture")


def audit(d,out,pin):
    o,original_rec,pins=original(d);a=out/"tight/pilot";r=read(a/"period.json",pin)
    require(r["debug"] and r["rc"]==r["swap"]==0 and r["exe"]==pins["tight/build/native/cuda/harpq_granite_full"] and
        r["group"]!=original_rec["group"] and r["positions"]==64 and r["layout"]=="paired" and
        r["inputs"]==[original_rec["inputs"][i] for i in SELECT],"wrong diagnostic worker")
    for name,key,dt in (("scores.bin","scores","<f4"),("routes.bin","routes","<i4"),("io.txt","io",None)):
        def view(path,count,h):
            require(sha256_file(path)==h,"changed "+name)
            return (np.memmap(path,dtype=dt,mode="r") if dt else np.loadtxt(path,dtype="i8")).reshape(count,-1)
        require(np.array_equal(view(a/name,2,r[key]),view(d/"tight/q-serial"/name,10,original_rec[key])[list(SELECT)]),
                "native debug did not reproduce original scores, routes or packet ledger")
    dense,native=(np.memmap(p,dtype="<u2",mode="r").reshape(2,64,24,6,1024) for p in (out/"boundary.bin",a/"boundary.bin"))
    routes=np.fromfile(a/"routes.bin","<i4").reshape(2,64,24,8)
    result=[]
    for j,i in enumerate(SELECT):
        rr=np.array(o["rows"][i]["ordered"]);rd=route_differences(rr,routes[j])
        result.append(dict(request=i,first_boundary=boundary(dense[j],native[j]),routes=rd))
    return dict(requests=result,dense=sha256_file(out/"boundary.bin"),native=sha256_file(a/"boundary.bin"),
                router=sha256_file(out/"router.bin"),period=pin,clock=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--audit");a=p.parse_args()
    if a.audit:print(json.dumps(audit(a.study,a.out,a.audit),sort_keys=True))
    else:capture(a.study,a.out)
