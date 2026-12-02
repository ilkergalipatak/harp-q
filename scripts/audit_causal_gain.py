"""Recover fit decisions from all nine raw score arrays; verify the frozen map on calibration."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,scope,load
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_trellis_cal import Q4
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.block_codec_fit import INPUT
from harpq.causal_gain import ARMS,choose,grid,page
from harpq.conditional_up import CAL_INPUT
from harpq.ffn_floor import NAMES,contrast
from harpq.refinement_regret import decision
from harpq.split_purchase import spans
from harpq.w4_activation import FIT
from prepare_codec_fit import histories

OLD_FIT='be06f5d674e8f629e61c8d460d427151b0a46aa258bb1f3c8527d96eca56bae1'
OLD_A='07e10432666b3b4947f357f5871650135752721b2297a64da9d10f063a609f4e'


def inspect(p,old,pin,ids,pol,pagepin=None):
    r=json.loads((p/'result.json').read_text());scope(r);scope(old)
    check(r['scope']!=old['scope'] and all(r[k]==old[k] for k in ('manifest','fit','inputs','vbank','reference_bytes','book','maps','position'))
          and r['inputs']==pin and r['steps']==pol and r['gain_rule']=='output-before-add-v1' and
          r['received']==r['expected']==pagepin and set(r['pins'])==set(r['routes'])==set(pol) and
          r['pins']['unit']==old['pins']['funded'] and ('base' not in pol or r['pins']['base']==old['pins']['base']),
          'gain worker identity/control')
    w=load(p/'witness.npz',r['witness'],12<<20);v={};bills={}
    for k,levels in pol.items():
        q=(20,60,12 if k=='base' else 11,0);tr=r['routes'][k]
        check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else list(q) if n.endswith('up_proj')
                 else 'split-'+k) for n,t in tr.items()),'wrong applied route')
        amount=req=0
        for i in range(32):
            pre=f'L{i:02d}_';key=pre+k+'_';e=spans(*rank_masks(w[key+'ru'],w[key+'rd'],q))
            amount+=sum(n for _,n in e);req+=len(e)
            if k==r['witness_arm']:
                check(np.array_equal(w[pre+'down']*np.float32(1+levels[i//8]/16),w[pre+'scaled']),'wrong applied scale')
        bills[k]=dict(packet_bytes=amount,requests=req)
        v[k]=evaluate(p,k,r['pins'][k],ids,rows=len(ids))[0]
    return v,bills


def audit(d,prior,fit,panel,*,emit=False,cal=False):
    check(histories(fit,panel)==(d/'block-fit-inputs.i64').read_bytes(),'unbound fit')
    v,_=inspect(d/'gain-fit',read(d/'correction-fit/result.json',OLD_FIT),INPUT,array(fit,FIT),{k:grid(k) for k in ARMS})
    a,rows=choose({k:x[:,16:].mean(1) for k,x in v.items()});raw=page(a);pin=sha256(raw).hexdigest()
    out=dict(steps=a,gains=[1+n/16 for n in a],probes=rows,sha=pin,fit_windows=32,fit_targets=1536)
    if emit and any(a):
        with (d/'gain.page').open('xb') as f:f.write(raw)
    if not cal:return out
    check(any(a) and (d/'gain.page').read_bytes()==raw,'no eligible map or wrong fitted page')
    ids=array(panel/'targets.npy',read(panel/'seal.json',SEAL)['targets']);old=read(d/'correction-screen/result.json',OLD_A)
    v,b=inspect(d/'gain-screen',old,CAL_INPUT,ids,{'base':[0]*4,'unit':[0]*4,'gain':a},pin)
    qr=read(prior/'regret-q4/result.json',Q4);scope(qr);check(qr['inputs']==CAL_INPUT,'wrong external histories')
    v['q4']=evaluate(prior/'regret-q4','q4',qr['output'],ids)[0]
    changes={k:contrast(v['gain'],v[k]) for k in ('base','unit','q4')}
    out['calibration']=dict(ppl={k:float(np.exp(x[:,16:].mean())) for k,x in v.items()},changes=changes,logical=b,
            upper_logical_bytes_no_reuse=b['gain']['packet_bytes']+32*len(raw),internal=decision(changes['base']) and changes['unit']['upper95_nll']<0,
            external=changes['q4']['upper95_pct']<=1)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior','fit','panel'):p.add_argument(n,type=Path)
    p.add_argument('--emit',action='store_true');p.add_argument('--cal',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.fit,a.panel,emit=a.emit,cal=a.cal),indent=2,sort_keys=True,allow_nan=False))
