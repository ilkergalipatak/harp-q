"""Select complete role/block chains on fit windows and audit one resulting full-model score."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_down_geometry import PRIOR
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_trellis_cal import Q4
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.block_codec_fit import ARMS,INPUT,fit_bits,use_bit
from harpq.conditional_up import CAL_INPUT
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.refinement_regret import decision
from harpq.w4_activation import FIT
from prepare_codec_fit import histories


def audit(d,prior,fit,panel,cal=False):
    old=read(prior/'roles-screen/result.json',PRIOR);scope(old);seen={old['scope']}
    ids=array(fit,FIT);check(histories(fit,panel)==(d/'block-fit-inputs.i64').read_bytes(),'unbound fit input')
    def worker(tag,pin,ids,pol):
        p=d/tag;r=json.loads((p/'result.json').read_text());scope(r)
        check(r['scope'] not in seen and all(r[k]==old[k] for k in
              ('manifest','fit','vbank','alt_bank','book','alt_book','maps','reference_bytes','position')) and
              r['inputs']==pin and r['codec_masks']==pol and set(r['pins'])==set(r['routes'])==set(pol)
              and r['rule']=='eight-block-role-bits-v1','wrong isolated worker')
        seen.add(r['scope']);w=load(p/'witness.npz',r['witness'],10<<20);v={}
        for k,b in pol.items():
            tr=r['routes'][k];check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else
                   'tc' if use_bit(b,n) else 'v4') for n,t in tr.items()),'wrong projected codec choice')
            for i in range(32):
                check(all(np.array_equal(np.sort(w[f'L{i:02d}_{k}_'+rr]),np.arange(112)) for rr in ('ru','rd')),'bad group order')
            v[k]=evaluate(p,k,r['pins'][k],ids,rows=len(ids))[0]
        return r,v
    pol={'base':0,**{k:1<<i for i,k in enumerate(ARMS[1:])}}
    rf,fitv=worker('codec-fit',INPUT,ids,pol)
    bits,rows=fit_bits(np.stack([fitv[k][:,16:].mean(1) for k in ARMS]))
    out=dict(bits=bits,selected=[k for k,r in rows.items() if r['selected']],fit=rows,windows=32,targets=1536,
             result=sha256_file(d/'codec-fit/result.json'))
    if not cal:return out
    check(bits!=0,'empty mask did not earn calibration');z=read(panel/'seal.json',SEAL);a=array(panel/'targets.npy',z['targets'])
    r,v=worker('codec-map-screen',CAL_INPUT,a,{'base':0,'frozen':bits})
    check(r['pins']['base']==old['pins']['v4-v4'],'baseline calibration mismatch')
    q=read(prior/'regret-q4/result.json',Q4);scope(q);check(q['inputs']==CAL_INPUT and q['scope'] not in seen,'wrong external')
    v['up_only']=evaluate(prior/'roles-screen','tc-v4',old['pins']['tc-v4'],a)[0]
    v['q4']=evaluate(prior/'regret-q4','q4',q['output'],a)[0]
    ds={k:contrast(v['frozen'],v[k]) for k in ('base','up_only','q4')}
    out['calibration']=dict(ppl={k:float(np.exp(x[:,16:].mean())) for k,x in v.items()},comparisons=ds,
                            internal=decision(ds['base']),external=ds['q4']['upper95_pct']<=1)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','fit','panel'):p.add_argument(k,type=Path)
    p.add_argument('--cal',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    val=json.dumps(audit(a.root,a.prior,a.fit,a.panel,a.cal),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(val+'\n')
    print(val)
