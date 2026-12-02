"""Blind suffix quality and independently repriced selected partial-read evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,load,read,scope
from audit_gate_table_dev import Q4
from audit_seven_gains import GATE_Q4,identical
from audit_w2_first import evaluate
from audit_w4_activation import GATE,array
from harpq.channel_bands import LEAF
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.leaf_ladder import ARMS,counts,extent_lengths,leaf_span
from harpq.learned_bands import GATE_INPUT,MAPS,PACKED
from harpq.physical_cohort import PROMPT_DEV
from harpq.w4_activation import CATALOG


def check(x,msg):
    if not x:raise ValueError(msg)


def audit(root,prior,ext,w4,lb,floor):
    table=Path(__file__).resolve().parents[1]/'docs/evidence/mistral-attention-funding.sha256'
    pins={n:h for h,n in (s.split() for s in table.read_text().splitlines())}
    op=json.loads((root/'ladder-op/result.json').read_text());scope(op);seen={op['scope']}
    check(op['score']==sha256_file(root/'ladder/result.json') and op['bank']==PACKED,'wrong replay ancestry')
    eq=read(floor/'q4.json',Q4);check(eq['panel']==PROMPT_DEV,'wrong external development panel')
    gq=read(lb/'gate-q4/result.json',GATE_Q4);check(gq['inputs']==GATE_INPUT,'wrong external replication panel')
    results={};physical={};primary=True;external=None
    for phase,source,ids,pin in [('ladder','swap-paid',array(ext/'model-free/dev.npy',PROMPT_DEV),INPUT),
                                  ('ladder-gate','swap-gate',array(w4/'panel/gate.npy',GATE),GATE_INPUT)]:
        p=root/phase;r=json.loads((p/'result.json').read_text());scope(r)
        check(r['scope'] not in seen and (r['inputs'],r['manifest'],r['refit'],r['maps'],r['fit'])==
              (pin,MANIFEST,PACKED,MAPS,CATALOG) and set(r['pins'])==set(ARMS) and
              sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()==pin,'score identity')
        seen.add(r['scope']);prev=read(prior/source/'result.json',pins[source+'/result.json'])
        identical(p,'w6-23',r,prior/source,'w6-23',prev)
        q4=(np.asarray(eq['rows']) if phase=='ladder' else evaluate(lb/'gate-q4','q4',gq['output'],ids)[0])
        w=load(p/'witness.npz',r['witness'],40<<20);loss={arm:evaluate(p,arm,digest,ids)[0] for arm,digest in r['pins'].items()}
        results[phase]={'q4_ppl':float(np.exp(q4[:,16:].mean())),'arms':{}}
        for arm in ARMS:
            v=loss[arm];x=dict(ppl=float(np.exp(v[:,16:].mean())),control=contrast(v,loss['w6-23']),q4=contrast(v,q4))
            results[phase]['arms'][arm]=x
            if arm=='wide30':
                primary &= x['control']['upper95_nll']<0
                if phase=='ladder':external=x['q4']['upper95_pct']<=1
            if arm=='w6-23':continue
            ops=[];errs=[]
            check(set(r['routes'][arm])==set(NAMES),'incomplete FFN graph')
            for i in range(32):
                k=f'L{i:02d}_{arm}_';rank=w[k+'rank'];ks=counts(arm)
                check(rank.dtype==np.uint8 and rank.shape==(64,64,ks[0]) and rank.max()<112 and
                      np.all(np.diff(np.sort(rank.astype('i2'),axis=-1),axis=-1)>0),'invalid packet choices')
                prefix=rank[0,16].astype('i8')
                lens=extent_lengths(arm,np.r_[prefix,np.setdiff1d(np.arange(112),prefix)])
                check(np.array_equal(lens,w[k+'extents']) and r['routes'][arm][f'model.layers.{i}.mlp.up_proj']==list(ks),'extent mismatch')
                if phase=='ladder':
                    z=op['rows'][k];expected=[[j,int(lens[j]),leaf_span(j,int(lens[j]))[1]] for j in np.flatnonzero(lens).tolist()]
                    check(z['calls']==expected and set(z['errors'])=={'up','down'} and all(0<=e<2e-5 for e in z['errors'].values()),'physical operator mismatch')
                    ops.extend(expected);errs.extend(z['errors'].values())
            if ops:physical[arm]=dict(guest_bytes=sum(c[2] for c in ops),calls=len(ops),max_relative_l2=max(errs))
    check(all(z['guest_bytes']==32*92*LEAF for z in physical.values()),'unequal physical payment')
    return dict(primary_internal=primary,external_dev=external,physical=physical,panels=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prior','ext','w4','lb','floor'):p.add_argument(name,type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args();result=audit(a.root,a.prior,a.ext,a.w4,a.lb,a.floor)
    s=json.dumps(result,indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(s+'\n')
    print(s)
