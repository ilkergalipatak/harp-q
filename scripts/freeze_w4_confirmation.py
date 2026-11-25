"""Freeze or reproduce disjoint WikiText test coordinates without any inference."""
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_mixed import TEST_SHA,TRAIN_SHA
from harpq.w4_confirmation import CAL_AUDIT,CANDIDATE,PRIOR,nearest_start,occurs
from audit_compact_budget import bound,read,require
from run_mistral_pilot import save


def freeze(a):
    model=a.pilot/'full'
    r=read(bound(model/'receipt.json',RECEIPT_SHA))
    cal=read(bound(a.cal/'final-audit.json',CAL_AUDIT));bound(a.cal/'parts/receipt.json',CANDIDATE)
    require(cal['gate']['pass'] and cal['receipt']==CANDIDATE,'wrong candidate calibration gate')
    p=read(bound(a.prior/'protocol.json',PRIOR));test=p['phases']['confirm']
    require(test['split']=='test' and test['data']==TEST_SHA and len(test['starts'])==32
            and len(test['excluded'])==96,'incomplete exclusion ledger')
    for n,h in r['tokenizer_sha256'].items():bound(model/n,h)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
    def tokens(f,h):
        text='\n\n'.join(pq.read_table(bound(f,h),columns=['text'])['text'].to_pylist())
        return np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    ids=tokens(a.test,TEST_SHA);train=tokens(a.train,TRAIN_SHA)
    require(len(ids)==test['count']==334660 and len(train)==2811494,'tokenization drift')
    old=[(s,s+129) for s in test['excluded']]+[(s,s+65) for s in test['starts']]
    starts=[nearest_start(i*len(ids)//128,(i+1)*len(ids)//128,old) for i in range(128)]
    w=np.stack([ids[i:i+65] for i in starts])
    require(w.shape==(128,65) and len(set(map(bytes,w)))==128 and not any(occurs(train,row) for row in w),
            'duplicate test window or exact window also exists in train')
    a.out.mkdir(mode=0o700)
    panels=[]
    for j in range(4):
        f=a.out/f'panel{j}.npy';np.save(f,w[j::4],allow_pickle=False);panels.append(sha256_file(f))
    save(a.out/'protocol.json',dict(prior=PRIOR,receipt=RECEIPT_SHA,candidate=CANDIDATE,calibration=CAL_AUDIT,
         test=TEST_SHA,train=TRAIN_SHA,corpus=len(ids),train_tokens=len(train),excluded=old,
         starts=starts,panels=panels))
    print(sha256_file(a.out/'protocol.json'),panels,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pilot','cal','prior','train','test','out'):p.add_argument('--'+k,type=Path,required=True)
    freeze(p.parse_args())
