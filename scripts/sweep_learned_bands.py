"""Rebuild warm placement and actual per-token extents from the sealed learned trajectory."""
import argparse
from pathlib import Path
from audit_ffn_floor import MANIFEST,load,read
from audit_w2_first import BANK
from budget_scope import cgroup
from harpq.anchor_residency import sizes
from harpq.b1_reader import cost,placement
from harpq.channel_bands import LEAF,index_requests
from harpq.band_gains import PAGE
from harpq.learned_bands import DEVICE_MAP_BYTES,HOST_MAP_BYTES,PACKED,QUALITY
from harpq.qsmall import admission_limits
from harpq.w4_activation import CATALOG
from read_mistral_parent_sweep import measure
from sweep_channel_histories import TOKENS


def schedule(pack,bank,fit,new,score,gib,reverse,*,gain_score=None,funded_score=None):
    ix=read(pack/'manifest.json',MANIFEST)['matrices'];b=read(bank/'manifest.json',BANK)['matrices']
    v=read(fit/'manifest.json',CATALOG)['matrices'];cm=read(new/'catalog.json',PACKED,2<<20)['layers']
    if gain_score and funded_score:raise ValueError('incompatible routes')
    sc=read(score/'result.json',gain_score or funded_score or QUALITY);routes=load(score/'witness.npz',sc['witness'],24<<20 if gain_score or funded_score else 12<<20)
    depth=3 if funded_score else 4
    costs={n:cost(b[n],'t',2 if n.endswith('gate_proj') else 1) if n in b else sizes(m,depth) for n,m in ix.items()}
    gp,hp,_=admission_limits(gib);extra=32*PAGE if gain_score else 0
    slots=placement(costs,gp-(8<<20)-49152-DEVICE_MAP_BYTES-extra,hp-(8<<20)-HOST_MAP_BYTES-extra)
    parents=[]
    for n in sorted(set(ix)-set(slots)):
        if n not in b:
            for i,(z,h) in enumerate(zip(ix[n]['size'][:depth],ix[n]['sha'][:depth],strict=True)):parents.append((n,str(i),z,pack/(n+'.'+str(i)),h))
        elif n.endswith('gate_proj'):
            parents.extend(((n,'g0',b[n]['sizes']['g0'],bank/(n+'.g0'),b[n]['sha']['g0']),
                            (n,'diag',v[n]['size'],fit/'diag'/(n+'.t1'),v[n]['sha']['diag'])))
        else:
            pin=cm[n.split('.')[2]][n.split('.')[-1].split('_')[0]]
            parents.append((n,'g0',b[n]['sizes']['g0'],new/(n+'.g0'),pin))
    requests=[]
    for row,pos in ((0,16),*(TOKENS[::-1] if reverse else TOKENS)):
        req=list(parents)
        for i in range(32):
            suffix='seven' if gain_score else 'routes';ids=routes[f'L{i:02d}_{suffix}'][row,pos].tolist()
            if len(ids)!=(7 if gain_score else 23 if funded_score else 8) or ids!=sorted(set(ids)) or not 0<=ids[0]<=ids[-1]<112:raise ValueError('bad learned route')
            for k in ids:req.append((f'L{i:02d}',f'joint:{k}',4*LEAF,new/f'L{i:02d}.joint',cm[str(i)]['pages'][k][1],k*4*LEAF,112*4*LEAF))
        requests.append(req)
    return index_requests(requests)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pack','bank','fit','new','score','out'):p.add_argument(n,type=Path)
    p.add_argument('gib',type=int,choices=(2,4));p.add_argument('--reverse',action='store_true');p.add_argument('--gain-score')
    p.add_argument('--funded-score');a=p.parse_args();a.lanes=8
    measure(a,cgroup(a.gib),*schedule(a.pack,a.bank,a.fit,a.new,a.score,a.gib,a.reverse,gain_score=a.gain_score,funded_score=a.funded_score))
