"""Freeze 64 fresh windows, excluding the complete prior W4 test ledger."""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_compact_budget import bound,read,require
from harpq.integrity import sha256_file
from harpq.mistral_mixed import TEST_SHA,TRAIN_SHA
from harpq.mistral_quality import RECEIPT_SHA
from harpq.upper_holdout import upper_starts
from harpq.w4_confirmation import PROTOCOL,occurs
from run_mistral_pilot import save
from score_repaired_suffix import FAMILY

SUFFIX='71749b7594353e1933692ea7c3bd05e8d6dd129e51c3113909743410e926d2a2'


def freeze(a):
    root=a.pilot/'full';r=read(bound(root/'receipt.json',RECEIPT_SHA))
    prior=read(bound(a.prior/'inputs/protocol.json',PROTOCOL))
    cal=read(bound(a.prior/'clean-suffix.json',SUFFIX));bound(a.prior/'family/family.json',FAMILY)
    require(cal['family']==FAMILY and cal['gate']['pass'] and len(prior['starts'])==len(prior['excluded'])==128,
            'incomplete prior run')
    for k,h in r['tokenizer_sha256'].items():bound(root/k,h)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    def encode(f,h):
        raw='\n\n'.join(pq.read_table(bound(f,h),columns=['text'])['text'].to_pylist())
        return np.asarray(tok.encode(raw,add_special_tokens=False,truncation=False),dtype='<i8')
    test=encode(a.test,TEST_SHA);train=encode(a.train,TRAIN_SHA)
    require(len(test)==334660 and len(train)==2811494,'token stream changed')
    starts=upper_starts(len(test),prior['excluded'],prior['starts'])
    windows=np.stack([test[s:s+65] for s in starts])
    require(len(set(map(bytes,windows)))==64 and not any(occurs(train,row) for row in windows),'repeated content')
    a.out.mkdir(mode=0o700)
    hashes=[]
    for name,arr in [('ids',windows),('half0',windows[:32]),('half1',windows[32:])]:
        f=a.out/(name+'.npy');np.save(f,arr,allow_pickle=False);hashes.append(sha256_file(f))
    save(a.out/'protocol.json',dict(receipt=RECEIPT_SHA,family=FAMILY,calibration=SUFFIX,prior=PROTOCOL,
         train=TRAIN_SHA,test=TEST_SHA,starts=starts,ids=hashes[0],halves=hashes[1:]))
    print(sha256_file(a.out/'protocol.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pilot','prior','test','train','out'):p.add_argument('--'+k,type=Path,required=True)
    freeze(p.parse_args())
