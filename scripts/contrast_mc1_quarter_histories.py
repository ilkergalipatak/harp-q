"""Descriptive, untimed replay across a third reference; never changes admission."""
import argparse
import json
from pathlib import Path
from audit_mc1_quarter import archive,audit,compare_outputs,read,require
from harpq.lazy_experts import bound_bytes
from harpq.mc1_history_contrast import counts
from harpq.mc1_quarter import cases


def report(root,midroot,confirm,lang,pin,through=None):
    q=read(root/'verified.json',pin)
    require(q==audit(root,midroot,confirm,lang,q['ledger'],through=through))
    pins={name:h for h,name in (v.split() for v in bound_bytes(root/'receipts.sha256',q['ledger'],64<<10).decode().splitlines())}
    arms={};result={}
    for tag,g,row,key,arm,role in cases()[:through]:
        folder=root/tag;r=read(folder/'result.json',pins[tag+'/result.json']);v=q['periods'][tag]
        n=15+len(v['tokens']);pair=(row,key,arm)
        if role=='oracle':
            arms[pair]=[archive(folder/f,r[k],n) for f,k in (('issued.npz','issued'),('own.npz','archive'))]
            continue
        x,c=archive(folder/'own.npz',r['panels']['own']['archive'],n)
        (y,i),(z,f)=arms[pair]
        ix=v['trajectory']['compared_positions'];require(16<=ix<=min(n,len(y),len(z)))
        out=counts(c[:ix],i[:ix],f[:ix])
        for name,k in [('order','rank_differences'),('set','set_differences')]:
            d=out[name];require(sum(d.values())==32*ix and 32*ix-d['all_equal']-d['only_final_differs']==v['oracle'][k])
        diag={}
        for label,scores,ranks,reference in [('physical_vs_final',x,c,(z,f)),('issued_vs_final',y,i,(z,f))]:
            proof=compare_outputs(scores[:ix],ranks[:ix],tuple(u[:ix] for u in reference))
            diag[label]={k:proof[k] for k in ('max_abs','max_rel','greedy_differences','rank_differences','set_differences')}
        result[tag]=dict(**out,positions=ix,shared_emissions=v['trajectory']['common_emissions'],numerical=diag)
    return dict(qualification=pin,periods=result,retrospective=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','midroot','confirm','lang'):p.add_argument(k,type=Path)
    p.add_argument('pin');p.add_argument('--through',type=int)
    a=p.parse_args();print(json.dumps(report(**vars(a)),sort_keys=True,allow_nan=False))
