"""Offline same-price full-model comparison. No latency claims from language-oracle runs."""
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
from harpq.block_codec_fit import INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.learned_bands import MAPS
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import decision
from harpq.split_purchase import spans,INPUT_C,SEAL_C
from harpq.v4_prefix import BOOK
from v4_temperature_study import QREC


def audit(d,panel,qdir,prior,phase,raw):
    c=phase=='confirm';sub='confirm' if c else 'screen';pin=INPUT_C if c else CAL_INPUT
    b=d/'gram-bank';p=d/f'gram-{phase}';br=json.loads((b/'result.json').read_text())
    cat=read(b/'catalog.json',br['catalog'],2<<20);fit=read(d/'gram-fit/result.json',cat['gram_fit'],2<<20)
    r=json.loads((p/'result.json').read_text());q=read(qdir/'result.json',QREC['C' if c else 'A'])
    old=read(prior/f'reuse-{sub}/result.json',RECEIPTS[sub][1]);seal=read(panel/'seal.json',SEAL_C if c else SEAL)
    ids=array(panel/'targets.npy',seal['targets'])
    for o in (fit,br,r,q,old):scope(o)
    check(len({o['scope'] for o in (fit,br,r,q,old)})==5 and fit['inputs']==INPUT and
          fit['pins']['base']=='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8' and
          (cat['format'],cat['parent'],cat['map'],cat['book'],cat['shards'])==('HQGMUP01',VBANK,MAPS,BOOK,{n:v[1] for n,v in SHARDS.items()}) and
          len(fit['grams'])==32 and r['overlay']==br['catalog'] and r['gram_fit']==cat['gram_fit'] and
          all(r[k]==old[k] for k in ('manifest','maps','book','vbank','fit','reference_bytes','inputs')) and
          r['inputs']==pin==seal['inputs']==q['inputs'] and r['pins']['base']==old['pins'][ARM],'source or control drift')
    w=load(p/'witness.npz',r['witness'],16<<20)
    logical={};base=leaf=0;witnesses=[];loss={}
    for i in range(32):
        z=cat['layers'][str(i)];tag=f'L{i:02d}';n=f'model.layers.{i}.mlp.up_proj'
        check(z['base_bytes']==r['reference_bytes'][n] and z['child_bytes']==112*LEAF and
              len(z['parents'])==len(z['leaves'])==112,'different per-layer price')
        arr=np.asarray(br['stats'][str(i)]['metric_witness'])
        check(arr.shape==(2,2,3) and np.isfinite(arr).all() and (arr>=0).all(),'invalid metric witnesses')
        witnesses.extend(arr.reshape(-1,3));base+=z['base_bytes'];leaf+=z['child_bytes']
        if raw:
            check(sha256_file(b/(tag+'.up'))==z['child'] and sha256_file(b/(tag+'.g0'))==z['g0'] and
                  sha256_file(d/'gram-fit'/(tag+'.gram'))==fit['grams'][n],'wrong raw source')
    v=np.array(witnesses)
    check(np.allclose(v[:,1],v[:,2],atol=1e-10,rtol=2e-4) and (v[:,2]<=v[:,0]+np.maximum(1e-10,v[:,0]*2e-5)).all(),'assignment mismatch')
    for k in ('base','gram'):
        tr=r['routes'][k];quota=(20,60,12,0)
        check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else list(quota) if n.endswith('up_proj')
              else 'split-'+k) for n,t in tr.items()),'different quota')
        amount=0
        for i in range(32):
            key=f'L{i:02d}_{k}_';rs=spans(*rank_masks(w[key+'ru'],w[key+'rd'],quota))
            amount+=sum(n for _,n in rs)
        check(amount==32*92*LEAF,'different paid prefix');logical[k]=amount
        loss[k]=evaluate(p,k,r['pins'][k],ids)[0]
    loss['q4']=evaluate(qdir,'q4',q['output'],ids)[0]
    vs={k:contrast(loss['gram'],loss[k]) for k in ('base','q4')}
    return dict(ppl={k:float(np.exp(y[:,16:].mean())) for k,y in loss.items()},vs=vs,logical=logical,
                base_bytes=base,child_bytes=leaf,fit_positions=2048,targets=3072,weight_checks=len(v),
                max_witness_relative=float(np.max(abs(v[:,1]-v[:,2])/np.maximum(1e-30,v[:,1]))),
                internal=decision(vs['base']),external=vs['q4']['upper95_pct']<=1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','panel','qdir','prior'):p.add_argument(k,type=Path)
    p.add_argument('phase',choices=('screen','confirm'));p.add_argument('--raw',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.d,a.panel,a.qdir,a.prior,a.phase,a.raw),indent=2,sort_keys=True,allow_nan=False))
