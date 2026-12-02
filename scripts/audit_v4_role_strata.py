"""Evaluate paid/unpaid BF16 interventions separately from the real deployment paths."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_v4_reuse import ARM,RECEIPTS
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.conditional_up import CAL_INPUT
from harpq.ffn_floor import NAMES,contrast
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.v4_role_strata import ARMS,SINGLES,DEPTH,nominate,concentration
from v4_temperature_study import QREC


def audit(d,panel,prior,qdir,depth_prior=None):
    depth=depth_prior is not None;arms=('base',*DEPTH,'up-unpaid') if depth else ARMS
    p=d/('depth-screen' if depth else 'strata-screen');r=json.loads((p/'result.json').read_text());scope(r)
    old=read(prior/'reuse-screen/result.json',RECEIPTS['screen'][1]);q=read(qdir/'result.json',QREC['A'])
    scope(old);scope(q);seal=read(panel/'seal.json',SEAL);ids=array(panel/'targets.npy',seal['targets'])
    check(len({x['scope'] for x in (r,old,q)})==3 and r['rule']==('eight-layer-unpaid-v1' if depth else 'all-layers-paid-unpaid-v1')
          and r['bf16_shards']=={k:v[1] for k,v in SHARDS.items()} and r['inputs']==q['inputs']==seal['inputs']==CAL_INPUT
          and all(old[k]==r[k] for k in ('manifest','reference_bytes','fit','inputs','book','maps','vbank'))
          and r['pins']['base']==old['pins'][ARM] and set(r['pins'])==set(r['routes'])==set(arms),'wrong graph or calibration')
    if depth:
        s=read(depth_prior/'strata-screen/result.json','7cc94b56701dc235a13b7a34b5e8d76d39268cf0f635475c9538b04e0bd1b007')
        check(r['scope']!=s['scope'] and all(r['pins'][k]==s['pins'][k] for k in ('base','up-unpaid')),'different original or all-layer endpoint')
    w=load(p/'witness.npz',r['witness'],20<<20);loss={};errors=[];keys=set()
    for k in arms:
        tr=r['routes'][k];check(set(tr)==set(NAMES) and all(v==('diag' if n.endswith('gate_proj') else
              list(QUOTA) if n.endswith('up_proj') else 'split-'+k) for n,v in tr.items()),'wrong route quota')
        loss[k]=evaluate(p,k,r['pins'][k],ids)[0]
        for i in range(32):
            key=f'L{i:02d}_{k}_';rank_masks(w[key+'ru'],w[key+'rd'],QUOTA)
            for role in ('up','down'):
                keys.add(key+role);v=np.asarray(r['probes'][key+role])
                check(v.shape==(2,4) and np.isfinite(v).all() and
                      np.linalg.norm(v[0]-v[1])<2e-4*np.linalg.norm(v[0])+1e-7,'materialized source/dot mismatch')
                errors.append(float(np.linalg.norm(v[0]-v[1])/max(1e-15,np.linalg.norm(v[0]))))
    check(set(r['probes'])==keys,'missing probes')
    loss['q4']=evaluate(qdir,'q4',q['output'],ids)[0]
    win={k:v[:,16:].mean(1) for k,v in loss.items()}
    if depth:
        return dict(ppl={k:float(np.exp(v.mean())) for k,v in win.items()},
                    vs_base={k:contrast(loss[k],loss['base']) for k in arms[1:]},
                    nomination=concentration(win['base'],win['up-unpaid'],{k:win[k] for k in DEPTH}),
                    projection_probes=len(keys),max_sampled_rel_l2=max(errors),positions=3072)
    inter={}
    for name,j,k,l in [('up','up-all','up-paid','up-unpaid'),('down','down-all','down-paid','down-unpaid'),
                       ('joint','both','up-all','down-all')]:
        dd=win[j]-win[k]-win[l]+win['base'];draws=np.random.default_rng(620520).integers(0,64,(10000,64))
        inter[name]=dict(mean_nll=float(dd.mean()),ci95=np.quantile(dd[draws].mean(1),[.025,.975]).tolist())
    return dict(ppl={k:float(np.exp(v.mean())) for k,v in win.items()},nomination=nominate(win['base'],{k:win[k] for k in SINGLES}),
                vs_base={k:contrast(loss[k],loss['base']) for k in ARMS if k!='base'},
                vs_q4={k:contrast(loss[k],loss['q4']) for k in ARMS},interaction=inter,
                projection_probes=len(keys),max_sampled_rel_l2=max(errors),positions=3072)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','panel','prior','qdir'):p.add_argument(k,type=Path)
    p.add_argument('--depth-prior',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.d,a.panel,a.prior,a.qdir,a.depth_prior),sort_keys=True,indent=2,allow_nan=False))
