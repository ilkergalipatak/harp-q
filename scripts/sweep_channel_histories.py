"""Eight distinct sealed token routes; same bytes, different physical arrangement."""
import argparse
from pathlib import Path
import numpy as np
from audit_ffn_floor import load,read
from budget_scope import cgroup
from harpq.channel_bands import JOINT,LEAF,index_requests
from read_mistral_parent_sweep import measure
from sweep_channel_bands import specs

TRACE='a05c0a0abae58d024d2991bc918747dd9682b775ca7eee733cbf591fe511dce3'
TOKENS=((3,17),(11,24),(19,31),(27,38),(35,45),(43,52),(51,59),(59,63))


def schedule(a):
    warm=specs(a);joint=bool(a.joint);parents=warm[:-(256 if joint else 1024)]
    t=read(a.trace/'result.json',TRACE);routes=load(a.trace/'witness.npz',t['witness'],12<<20)
    catalog=read(a.catalog,JOINT,2<<20)['layers'];seq=[(0,16),*(TOKENS[::-1] if a.reverse else TOKENS)]
    tokens=[]
    for row,pos in seq:
        req=list(parents)
        for i in range(32):
            ids=routes[f'L{i:02d}_routes'][row,pos].tolist()
            if len(ids)!=8 or ids!=sorted(set(ids)) or not 0<=ids[0]<=ids[-1]<112:raise ValueError('bad live route')
            if joint:
                for k in ids:req.append((f'L{i:02d}',f'joint:{k}',4*LEAF,a.joint/f'L{i:02d}.joint',catalog[str(i)][k][0],k*4*LEAF,112*4*LEAF))
            else:
                for role,stages in [('up',(1,)),('down',(1,2,3))]:
                    n=f'model.layers.{i}.mlp.{role}_proj'
                    for k in ids:
                        for stage in stages:
                            tag=f't{stage}';p=(a.fit/'diag' if role=='up' else a.bands)/(n+'.'+tag)
                            req.append((n,f'{tag}:{k}',LEAF,p,catalog[str(i)][k][1 if role=='up' else 1+stage],k*LEAF,112*LEAF))
        tokens.append(req)
    if tokens[0]!=warm:raise ValueError('route reconstruction disagrees with physical token')
    return index_requests(tokens)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pack','bank','fit','bands','physical','out'):p.add_argument(n,type=Path)
    p.add_argument('gib',type=int,choices=(2,4));p.add_argument('--joint',type=Path)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--reverse',action='store_true');a=p.parse_args();a.lanes=8
    files,paths=schedule(a);measure(a,cgroup(a.gib),files,paths)
