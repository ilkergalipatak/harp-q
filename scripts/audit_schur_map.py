"""Sealed half-panel inputs, exact finite layer interventions, and held combination score."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.block_codec_fit import INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.ffn_floor import NAMES
from harpq.lazy_experts import bound_bytes
from harpq.refinement_regret import QUOTA
from harpq.split_purchase import spans
from harpq.v4_language_map import FIRST,LAST,CAT,ARMS,select,decision16,distinct_scores
from harpq.w4_activation import FIT

BASE='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8'


def split(d):
    v=bound_bytes(d/'block-fit-inputs.i64',INPUT,16384)
    for name,pin,z in [('first',FIRST,v[:8192]),('last',LAST,v[8192:])]:
        check(sha256(z).hexdigest()==pin,'wrong half')
        with (d/f'schur-{name}.i64').open('xb') as f:f.write(z)


def worker(d,phase,ids,expected,old,paired):
    fit=phase=='fit';p=d/(('map-pair-' if paired else 'map-')+phase);r=json.loads((p/'result.json').read_text());scope(r)
    pin=FIRST if fit else LAST
    check(r['inputs']==pin==sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest() and r['overlay']==CAT and
          r['vbank']==VBANK and r['layer_masks']==expected and set(r['pins'])==set(r['routes'])==set(expected),
          'wrong layer mask, inputs, or authenticated overlay')
    v=load(p/'witness.npz',r['witness'],16<<20);scores={};price=32*92*LEAF
    for k in expected:
        check(set(r['routes'][k])==set(NAMES),'wrong traversal');bill=0
        for n,t in r['routes'][k].items():
            check(t==('diag' if n.endswith('gate_proj') else list(QUOTA) if n.endswith('up_proj') else 'split-'+k),'wrong precision')
        for i in range(32):
            name=f'L{i:02d}_{k}_';bill+=sum(n for _,n in spans(*rank_masks(v[name+'ru'],v[name+'rd'],QUOTA)))
        check(bill==price,'wrong total logical price')
        if paired:
            check(r['rows']==dict(unique=16,executed=32),'wrong executed batch')
            scores[k]=distinct_scores(evaluate(p,k,r['pins'][k],np.concatenate((ids,ids)),rows=32)[0])
        else:scores[k]=evaluate(p,k,r['pins'][k],ids,rows=16)[0]
    diff=float(np.abs(scores['base']-old).max())
    check(diff<=1e-3,'different 16-window stock control')
    return {k:v[:,16:].mean(1) for k,v in scores.items()},diff


def audit(d,fit,hold=False,paired=False):
    ids=array(fit,FIT);original=evaluate(d/'schur-bank','base',BASE,ids,rows=32)[0]
    fs,err=worker(d,'fit',ids[:16],{'base':0,**{k:1<<i for i,k in enumerate(ARMS)}},original[:16],paired)
    pick=select(fs['base'],np.stack([fs[k] for k in ARMS]))
    if not hold:return dict(selection=pick,fit_stock_nll_max_diff=err,targets=768,logical_bytes=32*92*LEAF)
    snapshot='map-pair-selection.json' if paired else 'map-selection.json'
    check(pick['bits']!=0 and json.loads((d/snapshot).read_text())['selection']==pick,'no frozen mask')
    hs,err=worker(d,'hold',ids[16:],{'base':0,'frozen':pick['bits']},original[16:],paired)
    return dict(**decision16(hs['frozen']-hs['base']),bits=pick['bits'],layers=pick['layers'],
                ppl={k:float(np.exp(v.mean())) for k,v in hs.items()},hold_stock_nll_max_diff=err,targets=768)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','fit','hold'));p.add_argument('d',type=Path);p.add_argument('fit',type=Path,nargs='?')
    p.add_argument('--paired-batch',action='store_true');a=p.parse_args()
    if a.phase=='prepare':split(a.d)
    else:print(json.dumps(audit(a.d,a.fit,a.phase=='hold',a.paired_batch),sort_keys=True,indent=2,allow_nan=False))
