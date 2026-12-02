"""Portable causal language and whole-bank frame-price audit, separate from any serving clocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_v4_reuse import ARM,RECEIPTS
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.learned_bands import MAPS
from harpq.refinement_regret import QUOTA,decision
from harpq.split_purchase import spans
from price_q4_endpoint import summarize,GG
from v4_temperature_study import QREC


def audit(d,panel,prior,qdir,raw):
    b=d/'q4-affine-bank-v1';p=d/'affine-screen';pin='81da0c5b7252be666b33e21101cb2dc9e9c43db53168a9f5ac9c912b2b9aca6b'
    cat=read(b/'catalog.json',pin,2<<20);br=json.loads((b/'price.json').read_text());r=json.loads((p/'result.json').read_text())
    old=read(prior/'reuse-screen/result.json',RECEIPTS['screen'][1]);q=read(qdir/'result.json',QREC['A'])
    seal=read(panel/'seal.json',SEAL);ids=array(panel/'targets.npy',seal['targets']);arms=('base','w2-only','w4-only','affine')
    for o in (old,q,r):scope(o)
    ev=dict(x.split() for x in br['events'].splitlines())
    check(len({o['scope'] for o in (r,q,old,br)})==4 and ev['oom']==ev['oom_kill']=='0' and
          0<br['host_peak']<=4<<30 and br['gguf']==cat['source']==GG and cat['maps']==br['maps']==MAPS and
          br['grid']==sha256_file(b/'prices.npy')=='dacb82307c72e8f0f0efec7b32758b209dd826733f3e7328ef0767fcf8186a20' and
          r['affine_catalog']==pin and r['pins']['base']==old['pins'][ARM] and set(r['pins'])==set(arms)
          and all(r[k]==old[k] for k in ('reference_bytes','maps','book','vbank','fit','inputs','manifest')) and
          r['inputs']==CAL_INPUT==q['inputs']==seal['inputs'] and r['vbank']==VBANK,'wrong scorer or control')
    price=summarize(np.load(b/'prices.npy',allow_pickle=False),True);size=(b/'catalog.json').stat().st_size
    check(price==br['summary'] and price['price_pass'] and
          price['parent_B_with_descriptor']+4096*((size+4095)//4096)<=price['original_parent_B'],'unfunded bank')
    h=sha256();wit=load(p/'witness.npz',r['witness'],16<<20)
    for i in range(32):
        z=cat['layers'][str(i)];check(len(z['frames'])==112,'wrong stripe count')
        for a,c in z['frames']:h.update(bytes.fromhex(a));h.update(bytes.fromhex(c))
        if raw:
            for ext in ('g0','up'):
                path=b/f'L{i:02d}.{ext}'
                check(sha256_file(path)==z[ext] and path.stat().st_size==112*(36 if ext=='g0' else 35)*4096,'changed bank')
    check(h.hexdigest()==cat['ordered']==br['ordered_frames']==r['affine_ordered']==
          '0845850cb0bd039d5ee7bdd7f6c71a83c01b2f611804e643241e9f5d5b1f41d5','changed price witness')
    loss={}
    for k in arms:
        tr=r['routes'][k]
        check(set(tr)==set(NAMES) and all(v==('diag' if n.endswith('gate_proj') else list(QUOTA) if n.endswith('up_proj')
              else 'split-'+k) for n,v in tr.items()),'changed purchases')
        for i in range(32):
            key=f'L{i:02d}_{k}_';parts=spans(*rank_masks(wit[key+'ru'],wit[key+'rd'],QUOTA))
            check(sum(n for _,n in parts)==92*35*4096,'wrong prefix bill')
        loss[k]=evaluate(p,k,r['pins'][k],ids)[0]
    loss['q4']=evaluate(qdir,'q4',q['output'],ids)[0];base={k:contrast(loss[k],loss['base']) for k in arms[1:]}
    ext=contrast(loss['affine'],loss['q4'])
    return dict(targets=3072,ppl={k:float(np.exp(v[:,16:].mean())) for k,v in loss.items()},vs_base=base,vs_q4=ext,
          internal=decision(base['affine']),external=ext['upper95_pct']<=1,framed=price,catalog_B=size,
          logical_optional_B=32*92*35*4096)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','panel','prior','qdir','out'):p.add_argument(k,type=Path)
    p.add_argument('--raw',action='store_true');a=p.parse_args();v=audit(a.d,a.panel,a.prior,a.qdir,a.raw)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
