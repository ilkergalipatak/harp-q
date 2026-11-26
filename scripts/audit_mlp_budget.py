"""Independently recalculate the train-only MLP decision from the saved vocabulary scores."""
import argparse
from pathlib import Path

import numpy as np

from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import require
from harpq.group_balance import CAL_SHA
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE
from harpq.w4_confirmation import CAL_AUDIT
from mistral_tail import bound, tensor


def recount(x,teacher,labels,*,cutoff=1000,marker=21984):
    require(x.ndim==3 and x.shape==teacher.shape and x.shape[:2]==labels.shape
            and x.dtype==teacher.dtype==np.float32 and labels.dtype.kind in 'iu'
            and labels.size and 0<=labels.min()<=labels.max()<x.shape[-1]
            and 1<cutoff<=x.shape[-1] and 0<=marker<x.shape[-1],'wrong scores or labels')
    windows=[];matches=tail=extra=sentinel=0
    for y,t,gold in zip(x,teacher,labels,strict=True):
        require(np.isfinite(y).all() and np.isfinite(t).all(),'nonfinite score')
        a=y.astype(np.float64);picks=a.argmax(1)
        windows.append(float(np.mean(np.logaddexp.reduce(a,axis=1)-a[np.arange(len(y)),gold])))
        matches+=int((picks==t.argmax(1)).sum());sentinel+=int((picks==marker).sum())
        for v,p in zip(t,picks,strict=True):
            rank=1+len(v)-np.searchsorted(np.sort(v),v[p],side='right')
            if rank>=cutoff:
                tail+=1;extra+=int(p!=marker)
    return np.array(windows),matches,tail,extra,sentinel


def verify(root,idsfile,controls):
    source=root/'summary.json';s=read(source);c=read(bound(controls/'final-audit.json',CAL_AUDIT))
    require(s['train']==CAL_AUDIT and s['package']==PACKAGE and s['primary']=='down' and
            c['ids']==s['ids']==CAL_SHA and set(s['arms'])=={'standard','up','down'},'different trial')
    ids=np.load(bound(idsfile,CAL_SHA),allow_pickle=False);require(ids.shape==(32,65),'wrong panel')
    def control(k,h):
        d=controls/k;r=read(bound(d/'report.json',h))
        require(r['mode']==k and r['ids']==CAL_SHA,'different archived control')
        return tensor(d/'logits.npy',r['logits'],32)
    original=control('original',c['posthoc_calibration_controls']['original']['report'])
    prefix=control('balanced',c['reports']['balanced'])[:,:8]
    arms={};losses={};tails={}
    for k,r in s['arms'].items():
        x=tensor(root/(k+'.npy'),r['scores'],32)
        require(np.allclose(x[:,:8],prefix,atol=.002,rtol=.002) and
                np.array_equal(x[:,:8].argmax(-1),prefix.argmax(-1)) and
                float(abs(x[:,:8]-prefix).max())==r['prefix_max_abs'],'first eight positions diverged')
        loss,match,n,extra,sentinel=recount(x,original,ids[:,1:])
        stats=r['totals'];totals=stats['tail_tokens'];val=float(loss.mean());ppl=float(np.exp(val))
        require((match,n,extra,sentinel)==(stats['matches'],stats['tail'],stats['tail']-totals.get('21984',0),
                stats['sentinel']) and np.allclose(loss,r['windows'],rtol=0,atol=1e-12) and
                abs(val-r['nll'])<1e-12 and abs(ppl-r['ppl'])<1e-10,'quality summary disagrees with scores')
        losses[k]=loss;tails[k]=(n,extra)
        arms[k]=dict(nll=val,ppl=ppl,matches=match,tail=n,non_sentinel_tail=extra,sentinel=sentinel)
    delta=losses['down']-losses['standard']
    sample=np.random.default_rng(20261126).choice(32,(10000,32),replace=True)
    ci=np.percentile(delta[sample].mean(axis=1),[2.5,97.5]);avg=float(delta.mean())
    advance=bool(avg<=0 and ci[1]<.02 and tails['down'][0]<tails['standard'][0]
                 and tails['down'][1]<=tails['standard'][1])
    gate=s['gate']
    require(np.allclose(ci,gate['interval'],rtol=0,atol=1e-12) and abs(avg-gate['mean'])<1e-12 and
            int((delta<0).sum())==gate['wins'] and advance==gate['advance'],'gate replay failed')
    return dict(source=sha256_file(source),arms=arms,mean=avg,interval=ci.tolist(),advance=advance)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','controls','out'):p.add_argument(k,type=Path)
    a=p.parse_args();save(a.out,verify(a.root,a.ids,a.controls))
