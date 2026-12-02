"""Reconstruct paid/bonus/miss masks position by position, independently of the scorer."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import load,scope
from audit_live_funded import check
from audit_v4_reuse import ARM,RECEIPTS
from audit_v4_reuse_physical import HOT
from audit_w2_first import evaluate
from harpq.channel_bands import LEAF
from harpq.ffn_floor import contrast
from harpq.integrity import sha256_file
from harpq.split_purchase import SEAL_C


def role(rank,n,hot,mask=None,ancestor=None):
    users,seq,_=rank.shape;ix=np.arange(users)[:,None]
    seen=np.zeros((users,112),bool);miss=[];bon=[]
    for t in range(seq):
        r=rank[:,t];paid=np.zeros_like(seen);paid[ix,r[:,:n]]=True
        m=paid.copy()
        if mask is not None:
            check(r.shape==(64,112) and (np.sort(r,axis=-1)==np.arange(112)).all(),'rank permutation')
            candidates=(seen&~paid)
            if ancestor is not None:candidates &= ancestor[:,t]
            ordered=candidates[ix,r];rows,cols=np.nonzero(ordered&(ordered.cumsum(1)<=4))
            m[rows,r[rows,cols]]=True
            check(np.array_equal(m,mask[:,t]) and (ancestor is None or not (m&~ancestor[:,t]).any()),
                  'not an actually available prefix or wrong bonus selection')
        miss.append((paid&~seen).sum(1));bon.append((m&~paid).sum(1));seen |= paid&hot
    return np.array(miss).T,np.array(bon).T


def audit(d,orig,panel,phase):
    refdir=orig/f'reuse-{phase}';bp=refdir/'result.json';check(sha256_file(bp)==RECEIPTS[phase][1],'frozen baseline')
    b=json.loads(bp.read_text());q=d/f'bonus-{phase}';o=json.loads((q/'result.json').read_text());scope(o);scope(b)
    check(o['scope']!=b['scope'] and o['hot']==HOT and o['mode']=='resident-four-v1' and
          all(o[k]==b[k] for k in ('manifest','inputs','fit','book','maps','vbank','reference_bytes')),'changed sources')
    key='resident-four';paid=b['routes'][ARM];new=o['routes'][key]
    check(set(new)==set(paid) and all(v==('diag' if n.endswith('gate_proj') else key) for n,v in new.items()),'graph coverage')
    check(sha256_file(orig/'reuse-hot.bool')==HOT and sha256_file(panel/'seal.json')==(SEAL if phase=='screen' else SEAL_C),
          'different panel or residency')
    seal=json.loads((panel/'seal.json').read_text());check(seal['inputs']==o['inputs'] and sha256_file(panel/'targets.npy')==seal['targets'],'labels changed')
    ids=np.load(panel/'targets.npy',allow_pickle=False)
    loss=evaluate(q,key,o['pins'][key],ids)[0];base_loss=evaluate(refdir,ARM,b['pins'][ARM],ids)[0]
    hot=np.fromfile(orig/'reuse-hot.bool','?').reshape(32,112,3)
    z=load(q/'witness.npz',o['witness'],64<<20);old=load(refdir/'witness.npz',b['witness'],32<<20)
    m0=np.zeros((64,64),int);m1=m0.copy();extra=m0.copy()
    for i in range(32):
        prefix=f'L{i:02d}_';paid=old[prefix+'paid'];anc=None
        for j,n in enumerate((20,60,12)):
            oldr=paid[:,:,:20] if j==0 else paid[:,:,20:]
            m0+=role(oldr,n,hot[i,:,j])[0]
            rank=z[prefix+('up' if j==0 else 'down')]
            mask=np.unpackbits(z[prefix+f'mask{j}'],axis=-1).astype(bool)
            check(mask.shape==rank.shape==(64,64,112),'wrong mask size')
            miss,bonus=role(rank,n,hot[i,:,j],mask,anc if j==2 else None)
            m1+=miss;extra+=bonus
            if j==1:anc=mask
    def warm(x):return float(x[:,16:].mean())
    l=contrast(loss,base_loss);oldb=warm(m0)*LEAF;newb=warm(m1)*LEAF;h2d=warm(extra)*34*4096
    report=dict(ppl=float(np.exp(warm(loss))),base_ppl=float(np.exp(warm(base_loss))),contrast=l,
             mean_bonus_leaves=warm(extra),baseline_optional=oldb,new_optional=newb,extra_payload=h2d,
             host_delta_pct=100*(newb/oldb-1),whole_h2d_delta_pct=100*h2d/1468829696,
             advance=bool(l['relative_ppl_pct']<=-1 and max(l['half_ppl_pct'])<0 and newb<=1.01*oldb and h2d<=.06*1468829696))
    if phase=='confirm':
        ex=panel.parent/'split-q4';r=ex/'result.json'
        check(sha256_file(r)=='e44b02709e18d6d39d5259471c4101992c4ba295e6dee29990ec0bee8069ef8d','wrong Q4')
        ref=evaluate(ex,'q4',json.loads(r.read_text())['output'],ids)[0]
        report.update(q4_ppl=float(np.exp(warm(ref))),vs_q4=contrast(loss,ref))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','panel'):p.add_argument(k,type=Path)
    p.add_argument('phase',choices=('screen','confirm'));p.add_argument('--out',type=Path);a=p.parse_args()
    s=json.dumps(audit(a.root,a.prior,a.panel,a.phase),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(s+'\n')
    print(s)
