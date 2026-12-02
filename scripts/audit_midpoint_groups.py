"""Select on the original fit rows; confirm the assembled path on separate token histories."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,read,scope
from audit_gate_table_dev import Q4
from audit_live_funded import check
from audit_midpoint_base import audit as global_audit,calib_loss
from audit_seven_gains import GATE_Q4,identical
from audit_w2_first import evaluate
from audit_w4_activation import GATE,array
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.learned_bands import GATE_INPUT,MAPS,PACKED
from harpq.midpoint_base import TRAIN,SELECT,GROUPS,applies,select_groups
from harpq.physical_cohort import PROMPT_DEV
from harpq.w4_activation import CATALOG,FIT,distinct_windows


def audit(root,prior,ext,w4,lb,floor,compose=False,panels=False):
    u=global_audit(root,prior,ext,w4,lb,floor)
    check(not u['advance'] and u['selected']=='half','different global experiment')
    receipt=lambda p:json.loads((root/p/'result.json').read_text())
    old=receipt('select');fit=receipt('fit');seen={old['scope'],fit['scope']};cal=array(w4/'panel/fit.npy',FIT)
    def verify(n,ip,assign):
        r=receipt(n);scope(r)
        check(r['scope'] not in seen and (r['inputs'],r['manifest'],r['fit'],r['refit'],r['maps'],r['base_fit'])==
            (ip,MANIFEST,CATALOG,PACKED,MAPS,sha256_file(root/'fit/result.json')) and set(r['pins'])==set(assign)
            and r['half_parents']=={k:[n for n in sorted(fit['matrices']) if applies(n,g)] for k,g in assign.items()},
            'wrong sensitivity experiment')
        for k in assign:
            t=r['routes'][k]
            check(set(t)==set(NAMES) and all(v==('diag' if n.endswith('gate_proj') else
                  [30,30,30,2] if n.endswith('up_proj') else 'paired-'+k) for n,v in t.items()),'changed work')
        seen.add(r['scope']);return r
    x=verify('screen',TRAIN,{'wide30':[],**{k:[k] for k in GROUPS}})
    loss={k:calib_loss(root/'screen',k,h,cal[:16]) for k,h in x['pins'].items()}
    baseline=loss.pop('wide30');chosen=select_groups(baseline,loss)
    out={'chosen':chosen,'training':{k:dict(relative_ppl_pct=float(100*np.expm1((v-baseline).mean())),
         wins=int((v<baseline).sum())) for k,v in loss.items()}}
    if not compose:return out
    check(chosen,'no intervention eligible');assign={'wide30':[],'composed':chosen}
    x=verify('compose',SELECT,assign);identical(root/'compose','wide30',x,root/'select','wide30',old)
    b,v=[calib_loss(root/'compose',k,x['pins'][k],cal[16:]) for k in assign]
    d=v-b;improve=float(-np.expm1(d.mean()));wins=int((d[8:]<0).sum())
    out.update(advance=bool(max(d[:8].mean(),d[8:].mean())<0 and wins>=5 and improve>=.005),wins=wins,
               confirmation_half_delta=[float(q.mean()) for q in (d[:8],d[8:])],validation_relative_ppl_pct=-100*improve)
    if not panels:return out
    check(out['advance'],'composition did not earn development access')
    dev=array(ext/'model-free/dev.npy',PROMPT_DEV);gate=array(w4/'panel/gate.npy',GATE)
    for a,b in [(cal,dev),(cal,gate),(dev,gate)]:distinct_windows(a,b)
    qd=read(floor/'q4.json',Q4);qg=read(lb/'gate-q4/result.json',GATE_Q4)
    check(qd['panel']==PROMPT_DEV and qg['inputs']==GATE_INPUT,'external panel identity')
    ledger=Path(__file__).resolve().parents[1]/'docs/evidence/mistral-funded-cost.sha256'
    pins={n:h for h,n in (v.split() for v in ledger.read_text().splitlines())}
    out.update(panels={},improves_both=True)
    for ph,priorphase,ip,ids,q in [('compose-dev','ladder',INPUT,dev,np.asarray(qd['rows'])),
         ('compose-gate','ladder-gate',GATE_INPUT,gate,evaluate(lb/'gate-q4','q4',qg['output'],gate)[0])]:
        r=verify(ph,ip,assign);ctrl=read(prior/priorphase/'result.json',pins[priorphase+'/result.json'])
        identical(root/ph,'wide30',r,prior/priorphase,'wide30',ctrl)
        b,v=[evaluate(root/ph,k,r['pins'][k],ids)[0] for k in assign]
        d=contrast(v,b);e=contrast(v,q)
        out['panels'][ph]=dict(ppl=[float(np.exp(z[:,16:].mean())) for z in (b,v,q)],incumbent=d,external=e)
        out['improves_both'] &= d['upper95_nll']<0
        if ph=='compose-dev':out['external_dev']=e['upper95_pct']<=1
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior','ext','w4','lb','floor'):p.add_argument(n,type=Path)
    p.add_argument('--compose',action='store_true');p.add_argument('--panels',action='store_true')
    p.add_argument('--out',type=Path);a=p.parse_args()
    x=audit(a.root,a.prior,a.ext,a.w4,a.lb,a.floor,a.compose or a.panels,a.panels)
    raw=json.dumps(x,indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
