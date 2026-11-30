"""Can spreading complete FFN base packets alone pay the measured 4 GiB latency gap?

Credit the entire measured host call even for a single base; ignore residual cost, added GPU
time and all donor penalties. Permit a different hindsight placement at every decode token.
This is conditional accounting with all other work fixed, not a realizable GPU configuration.
"""
import argparse
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from audit_k_prompt import audit as clock_audit
from audit_k_tail import bounded, need, MANIFEST
from harpq.k_anchor import layout
from harpq.k_resident import cost


def frontier(items):
    best={0:0}
    for size,value in items:
        if type(size)!=int or size<=0 or type(value)!=int or value<0:raise ValueError("bad base or time")
        new=best.copy()
        for n,t in best.items():
            new[n+size]=max(new.get(n+size,0),t+value)
        best=new
    sizes=sorted(best);values=[];high=0
    for n in sizes:
        high=max(high,best[n]);values.append(high)
    return sizes,values


def saving(table,budget):
    if budget<0:raise ValueError("negative capacity")
    costs,values=table
    return values[bisect_right(costs,budget)-1]


def minimum(tables,limit,needed):
    if sum(saving(t,limit) for t in tables)<needed:return None
    lo,hi=0,limit
    while lo<hi:
        mid=(lo+hi)//2
        if sum(saving(t,mid) for t in tables)>=needed:hi=mid
        else:lo=mid+1
    return lo


def analyze(root,att,fixture,manifest):
    parent=clock_audit(root,att,fixture,manifest,layer_budget=True)
    parent_pin=sha256((json.dumps(parent,sort_keys=True,allow_nan=False)+"\n").encode()).hexdigest()
    index=bounded(manifest,MANIFEST)["index"]; limits=set()
    tables=[]; rows=[]; plain=[]; primary=[]; near=[]
    for i in range(2):
        for history in ("r1-own","r3-common"):
            tag=f"u{i}-g4-{history}-"; ref=parent["cases"][tag+"plain"]
            run=bounded(root/"out"/(tag+"plain")/"packet/run.json",ref["run"])
            donor={k for k,p in run["slots"].items() if p=="gpu" and ".ffn_" in k}
            cap=sum(cost(k,index[k])[1] for k in donor)
            limits.add(cap); need(len(donor)==16 and len(run["steps"])==8,"changed 4 GiB FFN inventory")
            local=[]
            for step in run["steps"][1:]:
                hosts=step["scope"]["transfer"]["host"];keys=[v[0] for v in hosts]
                need(len(set(keys))==len(hosts)==80 and set(keys).isdisjoint(donor)
                     and all(run["slots"][k]=="ram" for k in keys),"changed host calls")
                items=[(layout(k,index[k]["kind"],*index[k]["shape"],0)[0],sum(v[3:]))
                       for k,v in zip(keys,hosts,strict=True)]
                table=frontier(items);tables.append(table);local.append(saving(table,cap))
            p,q,n=([round(v*1e6) for v in parent["cases"][tag+m]["gaps"]]
                   for m in ("plain","primary","near"))
            need(all(len(v)==7 for v in (p,q,n)) and max(a-b for a,b in zip(local,p,strict=True))<=0,
                 "different interval or impossible bound")
            rows.append(dict(tag=tag,optimistic_ns=local,harp_ns=p,primary_ns=q,near_ns=n))
            plain.extend(p);primary.extend(q);near.extend(n)
    need(len(limits)==1,"placement or budget changed")
    cap=limits.pop(); opt=[saving(t,cap) for t in tables];maxcap=max(t[0][-1] for t in tables)
    def result(control):
        # Compare integer sums; round the required saving up, not the target time.
        target=sum(control)*9//10
        required=sum(plain)-target
        return dict(target_ms=.9*mean(control)/1e6,required_saving_ms=required/len(tables)/1e6,
                    minimum_payload=minimum(tables,maxcap,required),possible=sum(opt)>=required)
    return dict(parent=parent_pin,intervals=len(plain),budget=cap,harp_ms=mean(plain)/1e6,
                maximum_saving_ms=mean(opt)/1e6,floor_ms=(mean(plain)-mean(opt))/1e6,
                primary=result(primary),near=result(near),pairs=rows,formal_gate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","att","fixture","manifest"):p.add_argument(n,type=Path)
    print(json.dumps(analyze(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
