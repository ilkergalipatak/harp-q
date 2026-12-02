"""Price each actual paid V4 prefix against the frozen hot slots on its own history."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_v4_bonus import role
from audit_v4_reuse import ARM,RECEIPTS
from audit_v4_reuse_physical import HOT
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.channel_bands import LEAF
from harpq.ffn_floor import NAMES,contrast
from harpq.lazy_experts import bound_bytes
from harpq.refinement_regret import decision
from harpq.split_purchase import SEAL_C,spans
from harpq.v4_role_strata import up_transfer
from v4_temperature_study import QREC


def audit(d,panel,qdir,prior,phase):
    arms=('base','late','early');c=phase=='confirm'
    raw=d/('upshift-'+phase);r=json.loads((raw/'result.json').read_text())
    old=read(prior/('reuse-'+phase)/'result.json',RECEIPTS[phase][1]);q=read(qdir/'result.json',QREC['C' if c else 'A'])
    seal=read(panel/'seal.json',SEAL_C if c else SEAL);targets=array(panel/'targets.npy',seal['targets'])
    for z in (r,old,q):scope(z)
    check(len({z['scope'] for z in (r,old,q)})==3 and r['pins']['base']==old['pins'][ARM]
          and all(r[k]==old[k] for k in ('manifest','maps','book','vbank','fit','inputs','reference_bytes'))
          and r['inputs']==seal['inputs']==q['inputs'] and set(r['routes'])==set(r['pins'])==set(arms),'wrong sources')
    w=load(raw/'witness.npz',r['witness'],64<<20);ow=load(prior/('reuse-'+phase)/'witness.npz',old['witness'],32<<20)
    hot=np.frombuffer(bound_bytes(prior/'reuse-hot.bool',HOT,32*112*3),'?').reshape(32,112,3)
    check(hot.sum()==1791,'cache size');loss={};cache={}
    for k in arms:
        tr=r['routes'][k];check(set(tr)==set(NAMES),'incomplete graph')
        for n,v in tr.items():
            expected='diag' if n.endswith('gate_proj') else list(up_transfer(k,int(n.split('.')[2]))[0]) if n.endswith('up_proj') else 'split-'+k
            check(expected==v,'unregistered quota')
        miss=np.zeros((64,64),int);total=0;peak=0
        for i in range(32):
            z=f'L{i:02d}_';p=z+k+'_';paid=w[p+'paid'];u=up_transfer(k,i)[0][0];plan=(u,60,12,0)
            check(paid.shape==(64,64,u+60) and paid.dtype==np.uint8 and paid.max()<112 and
                  all((np.diff(np.sort(x,axis=-1),axis=-1)>0).all() for x in (paid[:,:,:u],paid[:,:,u:])),'invalid ordered trace')
            if k=='base':check(np.array_equal(paid,ow[z+'paid']),'different baseline reads')
            ru,rd=w[p+'ru'],w[p+'rd'];ext=spans(*rank_masks(ru,rd,plan))
            price=sum(n for _,n in ext);check(price==(u+72)*LEAF and np.array_equal(paid[0,16],np.r_[ru[:u],rd[:60]]),'prefix/price mismatch')
            total+=price;peak=max(peak,price)
            for j,count in enumerate(plan[:3]):
                miss+=role(paid[:,:,:u] if j==0 else paid[:,:,u:],count,hot[i,:,j])[0]
        check(total==32*92*LEAF and (miss[:,0]*LEAF==total).all(),'logical/cold purchase drift')
        cache[k]=dict(optional=float(miss[:,16:].mean()*LEAF),logical=total,max_layer=peak)
        loss[k]=evaluate(raw,k,r['pins'][k],targets)[0]
    loss['q4']=evaluate(qdir,'q4',q['output'],targets)[0];vs={k:contrast(loss[k],loss['base']) for k in ('late','early')}
    external=contrast(loss['late'],loss['q4'])
    return dict(cache=cache,ppl={k:float(np.exp(v[:,16:].mean())) for k,v in loss.items()},vs_base=vs,
                late_vs_early=contrast(loss['late'],loss['early']),late_vs_q4=external,external=external['upper95_pct']<=1,
                advance=bool(decision(vs['late']) and cache['late']['optional']<=1.01*cache['base']['optional']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('d','panel','qdir','prior'):p.add_argument(n,type=Path)
    p.add_argument('phase',choices=('screen','confirm'));a=p.parse_args()
    print(json.dumps(audit(a.d,a.panel,a.qdir,a.prior,a.phase),sort_keys=True,indent=2,allow_nan=False))
