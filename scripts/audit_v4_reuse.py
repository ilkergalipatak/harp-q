"""Bind sequential purchase traces to accepted Mistral scores and price cache decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_ffn_floor import load,read,scope
from audit_live_funded import check
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.v4_residual_cache import capacity,fit_hot,replay

ARM='down60-twopass'
RECEIPTS={'screen':('b08bb175805982a4df93f4a27d00f8942371f2349b5879970f9fc13bcf917726',
                    '75fe5f89c3dbd05157e7e4936831b88aa1bb69d7746b54dc914157e6f44f1950'),
          'confirm':('a837505b692562c58dc2bc3492317ef3024673f73052bc465473ec50caacb57d',
                     '50dc04e0ec26c9ecd44170eddc21555ef2af7d8b85ccac5a08cba364764cfc77')}


def traces(d,prior,phase):
    p=prior/('split-'+phase);q=d/('reuse-'+phase);h,s=RECEIPTS[phase]
    old=read(p/'result.json',h);new=read(q/'result.json',s);scope(old);scope(new)
    check(old['scope']!=new['scope'] and all(old[k]==new[k] for k in
          ('inputs','fit','manifest','reference_bytes','vbank','book','maps')) and
          old['routes'][ARM]==new['routes'][ARM] and new['pins']=={ARM:old['pins'][ARM]} and
          sha256_file(q/(ARM+'.npz'))==old['pins'][ARM],'different language run')
    w=load(q/'witness.npz',new['witness'],32<<20);v=load(p/'witness.npz',old['witness'],16<<20)
    traces=[]
    for i in range(32):
        k=f'L{i:02d}_';z=w[k+'paid']
        check(z.shape==(64,64,80) and z.dtype==np.uint8 and
              np.array_equal(z[0,16],np.r_[v[k+ARM+'_ru'][:20],v[k+ARM+'_rd'][:60]]),'wrong trace witness')
        traces.append(z)
    return np.stack(traces,axis=2)


def audit(d,prior,schedule=None):
    a,c=[traces(d,prior,p) for p in RECEIPTS];archive={'row':c[0]};report={}
    for donors in (0,2,8):
        cap=capacity(donors);hot=fit_hot(a,donors)
        archive['hot'+str(donors)]=hot
        for mode in (('fixed',) if donors==0 else ('fixed','last')):
            data=np.array([[[r['hits'],r['oracle_cap'],r['optional'],r['net_delta']] for r in
                            replay(window,donors,mode,hot)] for window in c])
            check(data.shape==(64,64,4) and (data[:,0,0]==0).all() and
                  (data[:,:,0]<=data[:,:,1]).all() and (data[:,:,1]<=cap['slots']).all() and
                  (data[:,:,2]+data[:,:,0]*LEAF==422051840).all() and
                  (data[:,:,3]==cap['disk']-data[:,:,0]*LEAF).all(),'invalid reuse accounting')
            suffix=data[:,16:]
            report[f'{donors}-{mode}']=dict(**cap,mean_hits=float(suffix[:,:,0].mean()),
                hit_bytes=float(suffix[:,:,0].mean()*LEAF),hit_fraction=float(suffix[:,:,0].mean()/2944),
                mean_optional=float(suffix[:,:,2].mean()),net_extra=float(suffix[:,:,3].mean()),
                mean_oracle_lower_extra=float((cap['disk']-suffix[:,:,1]*LEAF).mean()),
                rows_with_net_savings=int((suffix[:,:,3].mean(1)<0).sum()),
                rows_mean_hits_range=[float(v) for v in (suffix[:,:,0].mean(1).min(),suffix[:,:,0].mean(1).max())])
    if schedule:
        with schedule.open('xb') as f:np.savez_compressed(f,**archive)
    return dict(policy=ARM,paid_digest={p:sha256(z.tobytes()).hexdigest() for p,z in zip(RECEIPTS,(a,c),strict=True)},
                windows=64,warm_positions=3072,cells=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--schedule',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    doc=audit(a.root,a.prior,a.schedule);raw=json.dumps(doc,indent=2,allow_nan=False,sort_keys=True)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
