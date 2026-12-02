"""Verify native KV controls and the untimed diagnostic selection panel."""
import argparse
import json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_ffn_floor import FIT,INPUT,MANIFEST,read,scope,load
from audit_gate_table_dev import Q4
from audit_qcompact import LIB
from harpq.anchor_residency import choose_slots,expected_step
from harpq.ffn_floor import NAMES,contrast,framed_bill,recover
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import spans
from harpq.mistral_quality import token_losses
from harpq.physical_cohort import PROMPT_DEV
from harpq.qsmall import admission_limits

QUALITY='5c48d931cab4af8894115810a7afb6fbaf7b8577082eb18246bb4f4984492115'

def audit(root,meta):
    ix=read(meta/'manifest.json',MANIFEST)['matrices']
    ids=np.load(BytesIO(bound_bytes(meta/'dev.npy',PROMPT_DEV,65536)),allow_pickle=False)
    old=read(root/'quality-run/result.json',QUALITY);ctrl=np.array(read(root/'q4.json',Q4)['rows'])
    raw={k:load(root/'quality-run'/(k+'.npz'),old['pins'][k],16<<20) for k in ('base','full','energy')}
    losses={k:recover(v,ids) for k,v in raw.items()};seen={old['scope']};native={}
    gc,rc,cap=admission_limits(4)
    for k,j in (('base',0),('full',0),('full',32),('base',32)):
        key=f'native-{k}-{j}';p=root/key;pin=sha256_file(p/'result.json');r=read(p/'result.json',pin)
        plan={n:(1 if k=='base' else 2) if n in NAMES else 4 for n in ix};slots=choose_slots(ix,plan,gc-(8<<20),rc-(8<<20))
        scope(r);warm=expected_step(ix,plan,slots,True);cold=expected_step(ix,plan,slots,False)
        if (r['scope'] in seen or (r['arm'],r['row'],r['inputs'],r['manifest'],r['kernel'])!=(k,j,INPUT,MANIFEST,LIB)
                or r['slots']!={n:list(z) for n,z in slots.items()} or r['embedding_bytes']!=64*8192 or
                not 0<r['gpu_peak']<=cap or r['steps']!=[[a,b,*(warm if a else cold)] for a,b in spans()]):
            raise ValueError('native geometry, repeats or budgets')
        seen.add(r['scope']);z=np.load(BytesIO(bound_bytes(p/'scores.npy',r['output'],9<<20)),allow_pickle=False)
        if z.shape!=(64,32000):raise ValueError('incomplete causal history')
        l=token_losses(z[None],ids[j:j+1,1:])[0];err=abs(l[16:]-losses[k][j,16:])
        moves=int((z.argmax(1)[16:]!=raw[k]['top'][j,16:]).sum())
        native[key]=dict(pin=pin,warm_parent_file=warm[0],warm_parent_h2d=warm[1],greedy_changes=moves,
            max_loss_delta=float(err.max()),mean_loss_delta=float(err.mean()),ppl=float(np.exp(l[16:].mean())),
            passed=bool(not moves and err.max()<=.15 and err.mean()<=.03))
    p=root/'diagnostic-run';dp=sha256_file(p/'result.json');d=read(p/'result.json',dp);scope(d)
    if (d['scope'] in seen or (d['manifest'],d['inputs'],d['fit'])!=(MANIFEST,INPUT,FIT) or
            d['reference_bytes']!=old['reference_bytes']):raise ValueError('wrong diagnostic graph')
    t=load(p/'witness.npz',d['witness'],2<<20);size=0
    if set(t)!={f'table{i}' for i in range(96)}:raise ValueError('missing predictor sidecar')
    for i,n in enumerate(NAMES):
        tab=t[f'table{i}'];r,c=ix[n]['shape']
        if (tab.shape!=(r//128,c//128) or tab.dtype!='f2' or not np.isfinite(tab).all() or
                tab.min()<0 or tab.max()!=1):raise ValueError('invalid per-matrix table')
        size+=tab.nbytes
    modes=('predict','oracle25','oracle75');diagnostic={}
    if set(d['pins'])!=set(modes) or set(d['routes'])!=set(modes):raise ValueError('wrong diagnostic arms')
    for k in modes:
        if set(d['routes'][k])!=set(NAMES):raise ValueError('incomplete diagnostic routes')
        cost=0;mass=[]
        for n,(count,b,h,v) in d['routes'][k].items():
            r,c=ix[n]['shape'];want=(3 if k=='oracle75' else 1)*r//512
            if (count!=want or b!=framed_bill(128,c,list(range(count)),r) or len(h)!=64 or len(v)!=5 or
                    not np.isfinite(v).all() or min(v)<=0 or max(v[1:])>v[0]*(1+1e-12) or
                    v[3]<max(v[1:3])*(1-1e-12) or
                    (k!='oracle75' and abs(v[4]-v[2 if k=='predict' else 3])>v[0]*1e-12)):
                raise ValueError('local error coverage or byte cap')
            cost+=b;mass.append(np.array(v[1:])/v[0])
        l=recover(load(p/(k+'.npz'),d['pins'][k],16<<20),ids)
        diagnostic[k]=dict(ppl=float(np.exp(l[:,16:].mean())),vs_q4=contrast(l,ctrl),vs_energy=contrast(l,losses['energy']),
            selected_framed=cost,mean_matrix_fraction=np.mean(mass,0).tolist())
    pred=diagnostic['predict']
    return dict(native=native,native_match=all(v['passed'] for v in native.values()),diagnostic=diagnostic,
         diagnostic_pin=dp,table_bytes=size,advance=(pred['vs_q4']['upper95_pct']<=1 and
         pred['vs_energy']['upper95_nll']<0 and pred['selected_framed']<=426000000))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','meta'):p.add_argument(n,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.root,a.meta),sort_keys=True,allow_nan=False))
