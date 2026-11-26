"""Seal untouched WikiText coordinates for one MLP policy before running model inference."""
import argparse
from pathlib import Path

import numpy as np

from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import require
from harpq.blind_dense import PROTOCOL as BLIND, _matches
from harpq.integrity import sha256_file
from harpq.mistral_mixed import TEST_SHA, TRAIN_SHA
from harpq.mistral_quality import DATA_SHA, RECEIPT_SHA
from harpq.repaired_envelope import PACKAGE
from harpq.upper_holdout import UPPER_PROTOCOL
from harpq.w4_confirmation import PROTOCOL, occurs
from mistral_tail import bound

CALIBRATION='68a73ec7714620e133565ab192dea0b416dee259ab00a20287dbea347d95647d'
PROOF='c29cd8c945b13b9558b4dcd36448cb09619d0eb5080a28aeb41d3809e5b5b481'


def fresh_panel(test,train,valid,prior,*,strata=64):
    require(strata>=1 and all(a.ndim==1 and a.dtype.kind in 'iu' and len(a)>=65 for a in (test,train,valid))
            and all(0<=s<e<=len(test) for s,e in prior),'invalid stream or ledger')
    starts=[];blocked=list(prior)
    for i in range(strata):
        lo=i*len(test)//strata;hi=(i+1)*len(test)//strata
        choices=np.arange(lo,hi-64)
        for s,e in blocked:choices=choices[(choices+65+64<=s)|(e+64<=choices)]
        for k in choices[np.argsort(abs(choices-((lo+hi)//2-32)),kind='stable')]:
            s=int(k);row=test[s:s+65]
            if _matches(test,row)==1 and not occurs(train,row) and not occurs(valid,row):
                starts.append(s);blocked.append((s,s+65));break
        else:raise ValueError('no clean window in stratum')
    return starts


def confirmation(delta,baseline,candidate):
    delta=np.asarray(delta,dtype='f8')
    require(delta.shape==(64,) and np.isfinite(delta).all() and
            all(0<=e<=n<=4096 for n,e in (baseline,candidate)),'missing paired windows or counts')
    blocks=delta.reshape(32,2).mean(1)
    order=np.random.default_rng(20261126).integers(0,32,(10000,32))
    lo,hi=np.percentile(blocks[order].mean(1),[2.5,97.5]);avg=float(delta.mean())
    return {'mean':avg,'interval':[float(lo),float(hi)],'wins':int((delta<0).sum()),
            'pass':bool(avg<=-.01 and hi<0 and candidate[0]<baseline[0] and candidate[1]<=baseline[1])}


def freeze(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    stamp=read(bound(a.calibration,CALIBRATION));proof=read(bound(a.proof,PROOF))
    require(stamp['gate']['advance'] and stamp['package']==PACKAGE and proof['source']==CALIBRATION
            and proof['advance'] and abs(proof['mean']-stamp['gate']['mean'])<1e-12,'unverified calibration')
    m=read(bound(a.model/'receipt.json',RECEIPT_SHA))
    for f,h in m['tokenizer_sha256'].items():bound(a.model/f,h)
    w=read(bound(a.w4,PROTOCOL));u=read(bound(a.upper,UPPER_PROTOCOL));b=read(bound(a.blind,BLIND))
    require(b['w4']==u['prior']==PROTOCOL and b['upper']==UPPER_PROTOCOL and
            [len(t) for t in (w['excluded'],w['starts'],u['starts'],b['starts'])]==[128,128,64,6],'wrong exclusions')
    old=w['excluded']+[[s,s+65] for s in w['starts']+u['starts']]+[[s,s+48] for s in b['starts']]
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    def tokens(path,h):
        text='\n\n'.join(pq.read_table(bound(path,h),columns=['text'])['text'].to_pylist())
        return np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    test,train,valid=[tokens(p,h) for p,h in ((a.test,TEST_SHA),(a.train,TRAIN_SHA),(a.validation,DATA_SHA))]
    require(tuple(map(len,(test,train,valid)))==(334660,2811494,292994),'changed tokenization')
    starts=fresh_panel(test,train,valid,old);rows=np.stack([test[s:s+65] for s in starts])
    a.out.mkdir(mode=0o700);files={}
    for name,v in [('ids',rows),('half0',rows[:32]),('half1',rows[32:])]:
        p=a.out/(name+'.npy');np.save(p,v,allow_pickle=False);files[name]=sha256_file(p)
    save(a.out/'protocol.json',dict(calibration=CALIBRATION,proof=sha256_file(a.proof),model=PACKAGE,
         train=TRAIN_SHA,test=TEST_SHA,validation=DATA_SHA,prior=[PROTOCOL,UPPER_PROTOCOL,BLIND],
         excluded=len(old),guard=64,starts=starts,files=files))
    print(sha256_file(a.out/'protocol.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('calibration','proof','model','w4','upper','blind','test','train','validation','out'):
        p.add_argument(k,type=Path)
    freeze(p.parse_args())
