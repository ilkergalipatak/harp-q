"""Portable audit of the paired early-block crossover on Mistral calibration A."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,scope,load
from audit_live_funded import check
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.conditional_up import CAL_INPUT
from harpq.ffn_floor import NAMES
from harpq.refinement_regret import QUOTA
from harpq.upstream_cross import ARMS,is_original,effects

PREVIOUS='36a26d5fbac4c98cfd7ca2ec9e2c7c79524615874cfdefda8d789297a68dedd3'


def audit(d,old,panel):
    p=d/'upstream-screen';r=json.loads((p/'result.json').read_text())
    prev=read(old/'transfer-screen/result.json',PREVIOUS);scope(prev);scope(r)
    check(r['scope']!=prev['scope'] and all(r[n]==prev[n] for n in
          ('manifest','reference_bytes','book','maps','vbank','fit','inputs','position','bf16_shards')) and
          r['inputs']==CAL_INPUT and r['cross']=='PUD-1' and set(r['pins'])==set(r['sources'])==set(r['routes'])==set(ARMS)
          and all(r['pins'][k]==prev['pins'][p] for k,p in [('000','base'),('001','bf16')]),'unbound graph/control')
    pairs=r['down_inputs'];check(set(pairs)==set(ARMS) and len(set(pairs.values()))==4 and
           all(pairs[k[:2]+'0']==pairs[k[:2]+'1'] and len(pairs[k])==64 for k in ARMS),'unpaired down inputs')
    ids=array(panel/'targets.npy',read(panel/'seal.json',SEAL)['targets']);means={}
    w=load(p/'witness.npz',r['witness'],12<<20)
    for k in ARMS:
        tr=r['routes'][k];s=r['sources'][k]
        check(set(s)==set(r['reference_bytes']) and len(s)==224 and set(tr)==set(NAMES) and
              all(t==('original' if is_original(k,n) else 'quant') for n,t in s.items()) and
              all(t==('original' if is_original(k,n) else 'diag' if n.endswith('gate_proj') else
                     list(QUOTA) if n.endswith('up_proj') else 'split-'+k) for n,t in tr.items()),'wrong matrix source')
        if k[-1]=='0':check(np.array_equal(np.sort(w['L01_'+k+'_rd']),np.arange(112)),'incomplete actual input rank')
        means[k]=evaluate(p,k,r['pins'][k],ids)[0][:,16:].mean(1)
    return dict(windows=64,targets=3072,ppl={k:float(np.exp(x.mean())) for k,x in means.items()},contrasts=effects(means))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior','panel'):ap.add_argument(n,type=Path)
    a=ap.parse_args();print(json.dumps(audit(a.root,a.prior,a.panel),indent=2,sort_keys=True,allow_nan=False))
