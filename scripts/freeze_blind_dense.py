"""Freeze a disjoint six-request panel and sealed corpus continuations, without loading network weights."""
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_memory_envelope import bound,read
from budget_scope import save
from harpq.blind_dense import select,schedule
from harpq.integrity import sha256_file
from harpq.mistral_mixed import TRAIN_SHA,TEST_SHA
from harpq.mistral_quality import DATA_SHA,RECEIPT_SHA
from harpq.upper_holdout import UPPER_PROTOCOL
from harpq.w4_confirmation import PROTOCOL


def freeze(a):
    m=read(bound(a.model/'receipt.json',RECEIPT_SHA))
    for f,h in m['tokenizer_sha256'].items():bound(a.model/f,h)
    w=read(bound(a.w4,PROTOCOL));u=read(bound(a.upper,UPPER_PROTOCOL))
    if (u['prior']!=PROTOCOL or w['test']!=u['test'] or u['test']!=TEST_SHA or
            [len(x) for x in (w['excluded'],w['starts'],u['starts'])]!=[128,128,64]):
        raise ValueError('incomplete prior test ledger')
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    def encode(path,h):
        text='\n\n'.join(pq.read_table(bound(path,h),columns=['text'])['text'].to_pylist())
        return np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    test,train,valid=[encode(p,h) for p,h in [(a.test,TEST_SHA),(a.train,TRAIN_SHA),(a.validation,DATA_SHA)]]
    if tuple(map(len,(test,train,valid)))!=(334660,2811494,292994):raise ValueError('tokenizer drift')
    old=w['excluded']+[[s,s+65] for s in w['starts']+u['starts']]
    starts,rows=select(test,train,valid,old)
    a.out.mkdir(mode=0o700);np.save(a.out/'prompts.npy',rows[:,:16],allow_pickle=False)
    np.save(a.out/'targets.npy',rows[:,16:],allow_pickle=False)
    save(a.out/'protocol.json',dict(version=1,model=RECEIPT_SHA,train=TRAIN_SHA,validation=DATA_SHA,test=TEST_SHA,
         w4=PROTOCOL,upper=UPPER_PROTOCOL,excluded_intervals=len(old),guard=64,starts=starts,
         prompts=sha256_file(a.out/'prompts.npy'),targets=sha256_file(a.out/'targets.npy'),order=schedule()))
    print(sha256_file(a.out/'protocol.json'),sha256_file(a.out/'prompts.npy'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','w4','upper','test','train','validation','out'):p.add_argument('--'+k,required=True,type=Path)
    freeze(p.parse_args())
