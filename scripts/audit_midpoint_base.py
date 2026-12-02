"""Recompute the calibration choice and the frozen paired development comparisons."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,load,read,scope
from audit_gate_table_dev import Q4
from audit_live_funded import check
from audit_seven_gains import GATE_Q4,identical
from audit_w2_first import evaluate
from audit_w4_activation import GATE,array
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.learned_bands import GATE_INPUT,MAPS,PACKED
from harpq.midpoint_base import TRAIN,SELECT,choose_strength
from harpq.physical_cohort import PROMPT_DEV
from harpq.w4_activation import CATALOG,FIT,distinct_windows


def calib_loss(p,arm,pin,ids):
    v=load(p/(arm+'.npz'),pin,4<<20)
    for k,d,sh in [('last','f4',(16,32000)),('lz','f8',(16,64)),('top','u2',(16,64)),('known','f4',(16,63))]:
        check(v[k].dtype==d and v[k].shape==sh and np.isfinite(v[k]).all(),'invalid compact calibration scores')
    y=v['last'].astype('f8');m=y.max(1)
    check(np.array_equal(y.argmax(1),v['top'][:,-1]) and
          np.allclose(v['lz'][:,-1],m+np.log(np.exp(y-m[:,None]).sum(1)),rtol=0,atol=1e-10),'normalizer')
    loss=v['lz']-np.column_stack([v['known'],y[np.arange(16),ids[:,-1]]])
    check(loss.min()>=0,'negative loss');return loss[:,16:].mean(1)


def audit(root,prior,ext,w4,lb,floor,panels=False):
    receipt=lambda n:json.loads((root/n/'result.json').read_text())
    f=receipt('fit');scope(f);fitpin=sha256_file(root/'fit/result.json');scopes={f['scope']}
    names={n for n in NAMES if not n.endswith('gate_proj')}
    check(f['bank']==PACKED and f['train']==TRAIN and set(f['matrices'])==names,'wrong fit')
    z=list(f['matrices'].values());check(all(v['groups']==458752 and v['bytes']>0 and
        all(0<x['changed']<=v['groups'] and np.isfinite(x['sse']) and x['sse']>=0 for x in v['arms'].values())
        and set(v['arms'])=={'half','full'} and np.isfinite(v['old_sse']) and v['old_sse']>0 for v in z),'fit records')
    def verify(n,pin,arms):
        r=receipt(n);scope(r);check(r['scope'] not in scopes and (r['inputs'],r['manifest'],r['fit'],r['refit'],r['maps'],r['base_fit'])==
               (pin,MANIFEST,CATALOG,PACKED,MAPS,fitpin) and set(r['pins'])==set(arms),'scorer identity')
        for k in arms:
            routes=r['routes'][k];check(set(routes)==set(NAMES),'incomplete graph')
            for name,t in routes.items():
                expected='diag' if name.endswith('gate_proj') else [30,30,30,2] if name.endswith('up_proj') else 'paired-'+k
                check(t==expected,'changed route budget')
        scopes.add(r['scope']);return r
    cal=array(w4/'panel/fit.npy',FIT);check(cal.shape==(32,65) and
         [sha256(v[:,:64].astype('<i8').tobytes()).hexdigest() for v in (cal[:16],cal[16:])]==[TRAIN,SELECT],'wrong split')
    arms=('wide30','half','full');r=verify('select',SELECT,arms)
    ls={k:calib_loss(root/'select',k,r['pins'][k],cal[16:]) for k in arms}
    name,advance=choose_strength(*(ls[k] for k in arms))
    out=dict(fit_frames_bytes=sum(v['bytes'] for v in z),groups=sum(v['groups'] for v in z),
             changed={k:sum(v['arms'][k]['changed'] for v in z) for k in arms[1:]},
             fit_sse_ratio={k:sum(v['arms'][k]['sse'] for v in z)/sum(v['old_sse'] for v in z) for k in arms[1:]},
             selected=name,advance=advance,calibration={k:[float(x[:8].mean()),float(x[8:].mean())] for k,x in ls.items()},
             confirmation_wins=int((ls[name][8:]<ls['wide30'][8:]).sum()))
    if not panels:return out
    check(advance,'development gate was not open');out.update(panels={},improves_both=True)
    ledger=Path(__file__).resolve().parents[1]/'docs/evidence/mistral-funded-cost.sha256'
    pins={n:h for h,n in (v.split() for v in ledger.read_text().splitlines())}
    dev=array(ext/'model-free/dev.npy',PROMPT_DEV);gate=array(w4/'panel/gate.npy',GATE)
    for a,b in [(cal,dev),(cal,gate),(dev,gate)]:distinct_windows(a,b)
    qd=read(floor/'q4.json',Q4);gq=read(lb/'gate-q4/result.json',GATE_Q4)
    check(qd['panel']==PROMPT_DEV and gq['inputs']==GATE_INPUT,'external panels')
    for phase,orig,pin,ids,external in [('dev','ladder',INPUT,dev,np.asarray(qd['rows'])),
            ('gate','ladder-gate',GATE_INPUT,gate,evaluate(lb/'gate-q4','q4',gq['output'],gate)[0])]:
        r=verify(phase,pin,['wide30',name]);p=root/phase;old=read(prior/orig/'result.json',pins[orig+'/result.json'])
        identical(p,'wide30',r,prior/orig,'wide30',old)
        ctrl,v=[evaluate(p,k,r['pins'][k],ids)[0] for k in ('wide30',name)]
        d=contrast(v,ctrl);q=contrast(v,external);out['improves_both'] &= d['upper95_nll']<0
        if phase=='dev':out['external_dev']=q['upper95_pct']<=1
        out['panels'][phase]=dict(ppl=[float(np.exp(t[:,16:].mean())) for t in (ctrl,v,external)],incumbent=d,external=q)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior','ext','w4','lb','floor'):p.add_argument(n,type=Path)
    p.add_argument('--panels',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    x=audit(a.root,a.prior,a.ext,a.w4,a.lb,a.floor,a.panels);raw=json.dumps(x,indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as fp:fp.write(raw+'\n')
    print(raw)
