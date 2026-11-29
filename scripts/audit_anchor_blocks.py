"""Read-only CPU replay of block budgets, ablations, closed selection and disjoint gate."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from audit_anchor_allocation import MANIFEST, PLAN, SEAL as OLD_SEAL, compare
from audit_mistral_anchor import check

SEAL='620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1'
GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'


def choose_by_rows(r):
    # Independent from the runner: rank 992 distinct joint counterfactual mean losses.
    b=np.asarray(r['w6'])
    values=[((np.asarray(r[f'b{i}-4'])-b).mean()+(np.asarray(r[f'b{j}-8'])-b).mean(),i,j)
            for j in range(32) for i in range(32) if i!=j]
    v,i,j=min(values)
    return i,j,float(v)


def rank_corr(a,b):
    def ranks(v):
        v=np.asarray(v,dtype='f8')
        return (v[:,None]>v).sum(1)+(v[:,None]==v).sum(1)/2
    x,y=ranks(a),ranks(b)
    return float(np.corrcoef(x,y)[0,1]) if x.std() and y.std() else None


def compare_gate(chosen,w6,rotated,predicted):
    w,r=compare(chosen,w6),compare(chosen,rotated)
    return {'w6':w,'rotated':r,'pass':bool(predicted<0 and w['mean']<=-.005 and w['upper']<0 and r['upper']<0)}


def audit(a):
    def bound(p,h):return json.loads(bound_bytes(p,h,1<<20))
    def read(p):return json.loads(p.read_bytes())
    c=bound(a.sweep/'chosen.json',a.chosen_sha)
    check(c['manifest']==MANIFEST and c['seal']==SEAL and c['gpu']==GPU,'choice source')
    seal=bound(a.panels/'seal.json',SEAL)['panels'];old=bound(a.old/'seal.json',OLD_SEAL)
    gram=set()
    for path,sha,n in [(a.old/(k+'.npy'),v['file'],16 if k=='cal' else 64) for k,v in old.items()]+[
                       (a.panels/(k+'.npy'),v['ids'],32 if k=='fit' else 64) for k,v in seal.items()]:
        check(sha256_file(path)==sha,'IDs hash')
        ids=np.load(path,allow_pickle=False)
        check(ids.shape==(n,65) and ids.dtype==np.int64,'IDs geometry')
        for row in ids:
            g={row[i:i+12].tobytes() for i in range(54)}
            check(not g & gram,'overlapping text');gram.update(g)
    n=2811494
    spans=[(k*n//512-64,k*n//512+65) for k in range(1,512)]
    spans.extend((s,s+65) for s in old['cal']['starts'])
    for k,count in [('fit',32),('gate',64)]:
        starts=seal[k]['starts']
        check(len(starts)==count,'panel count')
        for i,s in enumerate(starts):
            check(i*n//count<=s and s+65<=(i+1)*n//count and
                  all(e+64<=s or s+129<=b for b,e in spans),'overlapping coordinates')
            spans.append((s,s+65))
    m=bound(a.manifest,MANIFEST)['matrices']
    costs=np.zeros((32,3,2),dtype='int64')
    for name,mat in m.items():
        k=int(name.split('.')[2]);r,col=mat['shape']
        for q in range(2,5):costs[k,q-2]+=[sum(mat['size'][:q]),r*col//64+q*r*col//4]
    increments=np.diff(costs,axis=1)
    check(len(m)==224 and np.all(increments==c['stage']),'asymmetric stages')
    base=costs[:,1].sum(0);check(base[0]==5475663872,'baseline')
    def depths(*changes):
        p=[3]*32
        for k,d in changes:p[k]=d
        return p
    arms={'w6':depths(),**{f'b{i}-{d*2}':depths((i,d)) for i in range(32) for d in [2,4]}}
    def verify(r,plans,split):
        expect=np.zeros(2,dtype='int64')
        for i in range(32):
            for d in {p[i] for p in plans.values()}:expect+=costs[i,d-2]
        check(r['plans']==plans and set(r['windows'])==set(plans) and r['calls']==224 and
              r['manifest']==MANIFEST and r['gpu']==GPU and r['ids']==seal[split]['ids'] and
              [r['file'],r['h2d']]==list(expect),'coverage/bill')
        for v in r['windows'].values():
            check(len(v)==(32 if split=='fit' else 64) and np.isfinite(v).all(),'nonfinite/incomplete scores')
        return r['windows']
    rows={}
    for ix,h in zip(range(0,65,8),c['sources'],strict=True):
        wanted={n:arms[n] for n in list(arms)[ix:ix+8]}
        rows.update(verify(bound(a.sweep/f'group-{ix:02d}.json',h),wanted,'fit'))
    i,j,v=choose_by_rows(rows)
    check((i,j)==(c['donor'],c['receiver']) and abs(v-c['predicted'])<1e-12,'selection')
    plain={};max_diff=0
    for k in ['w6','b0-4','b31-8']:
        r=read(a.verify/f'fit-{k}.json'); w=verify(r,{k:arms[k]},'fit')[k]
        error=max(abs(np.array(w)-rows[k]));check(error==r['max_diff']<=1e-4,'batch witness')
        max_diff=max(max_diff,error);plain[k]=w
    chosen=depths((i,2),(j,4)); rotated=depths(((i+13)%32,2),((j+13)%32,4))
    gate={}
    for split,k,p in [('fit','chosen',chosen),('gate','w6',arms['w6']),('gate','chosen',chosen),('gate','rotated',rotated)]:
        r=read(a.verify/f'{split}-{k}.json')
        check(r['choice']==a.chosen_sha and [r['file'],r['h2d']]==base.tolist(),'unmatched intervention')
        w=verify(r,{k:p},split)[k]
        if split=='fit':actual=float((np.array(w)-plain['w6']).mean())
        else:gate[k]=w
    errs=bound(a.proxy,PLAN)['errors']
    proxy=np.array([np.sum([errs[n] for n in m if int(n.split('.')[2])==k],axis=0) for k in range(32)])
    effects={};rho={}
    for bits,ind in [(4,0),(8,2)]:
        e=np.array([np.mean(np.subtract(rows[f'b{k}-{bits}'],rows['w6'])) for k in range(32)])
        effects[str(bits)]=e.tolist();rho[str(bits)]=rank_corr(e,proxy[:,ind]-proxy[:,1])
    return dict(choice=a.chosen_sha,seal=SEAL,donor=i,receiver=j,predicted=v,actual_fit=actual,
                fit_interaction=actual-v,stage=c['stage'],per_gate_forward=base.tolist(),max_witness=max_diff,
                effects=effects,rank_vs_prior_local=rho,gate=compare_gate(gate['chosen'],gate['w6'],gate['rotated'],v),
                ppl={k:math.exp(np.mean(x)) for k,x in gate.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['panels','old','sweep','verify','manifest','proxy']:p.add_argument(k,type=Path)
    p.add_argument('chosen_sha')
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
