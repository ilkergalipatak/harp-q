"""Recompute logical read plans and paired language contrasts from the blind transfer worker."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_down_geometry import PRIOR
from audit_ffn_floor import load,read,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_trellis_cal import Q4
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.conditional_up import CAL_INPUT
from harpq.down_transfer import ARMS,bill,quota
from harpq.ffn_floor import NAMES,contrast
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import decision
from harpq.split_purchase import spans


def audit(d,prior,panel):
    p=d/'transfer-screen';r=json.loads((p/'result.json').read_text())
    old=read(prior/'roles-screen/result.json',PRIOR);q4=read(prior/'regret-q4/result.json',Q4)
    for z in (old,q4,r):scope(z)
    check(len({z['scope'] for z in (old,r,q4)})==3 and all(r[k]==old[k] for k in
          ('vbank','book','maps','manifest','fit','reference_bytes','position','inputs')) and
          r['inputs']==q4['inputs']==CAL_INPUT and r['pins']['base']==old['pins']['v4-v4'] and
          r['transfer']=='32-deep-or-wide-v1' and r['bf16_shards']=={k:h for k,(_,h) in SHARDS.items()} and
          r['position']==[0,16] and r['witness_arm']=='bf16' and set(r['pins'])==set(r['routes'])==set(ARMS),
          'worker identity, baseline, or input mismatch')
    w=load(p/'witness.npz',r['witness'],10<<20)
    ids=array(panel/'targets.npy',read(panel/'seal.json',SEAL)['targets']);costs={};loss={}
    for arm in ARMS:
        tr=r['routes'][arm];check(set(tr)==set(NAMES),'incomplete FFN')
        requests=size=0
        for i in range(32):
            q=quota(arm,i);n=f'model.layers.{i}.mlp.';special=arm=='bf16' and i==1
            check(tr[n+'gate_proj']=='diag' and tr[n+'up_proj']==list(q) and
                  tr[n+'down_proj']==('original-bf16' if special else 'split-'+arm),'wrong graph')
            def ranks(k):return [w[f'L{i:02d}_{k}_{key}'] for key in ('ru','rd')]
            ru,rd=ranks(arm)
            # Before the first changed down output there cannot be a different hidden state or route.
            first=24 if arm=='donor' else 1
            if i<=first:check(all(np.array_equal(x,y) for x,y in zip((ru,rd),ranks('base'))),'different upstream states')
            extents=spans(*rank_masks(ru,rd,q))
            if not special:
                size+=sum(length for _,length in extents);requests+=len(extents)
        if arm!='bf16':
            check(size==bill(arm) and requests==sum(sum(quota(arm,i)[:2]) for i in range(32)),'bad logical bill')
            costs[arm]=dict(optional_bytes=size,requests=requests)
        loss[arm]=evaluate(p,arm,r['pins'][arm],ids)[0]
    loss['q4']=evaluate(prior/'regret-q4','q4',q4['output'],ids)[0]
    vs={k:contrast(loss[k],loss['base']) for k in ARMS[1:]};e=contrast(loss['deep'],loss['q4'])
    return dict(windows=64,targets=3072,ppl={k:float(np.exp(x[:,16:].mean())) for k,x in loss.items()},
                vs_base=vs,deep_vs_q4=e,internal=decision(vs['deep']),external=e['upper95_pct']<=1,
                logical=costs,interaction_nll=vs['deep']['mean_nll']-vs['recipient']['mean_nll']-vs['donor']['mean_nll'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','panel'):p.add_argument(k,type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args()
    val=json.dumps(audit(a.root,a.prior,a.panel),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(val+'\n')
    print(val)
