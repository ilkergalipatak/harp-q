"""Freeze train-only fit and gate IDs. No inference and no access to old loss values."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from freeze_anchor_allocation import checked_git_blob
from harpq.anchor_allocation import stratified
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mistral_spec import TOKENIZER_FILES
from audit_anchor_allocation import SEAL


def freeze(a):
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(a.tok/n,h)
        elif sha256_file(a.tok/n)!=h:raise ValueError('tokenizer drift')
    if sha256_file(a.train)!=TRAIN_SHA:raise ValueError('train corpus drift')
    tok=AutoTokenizer.from_pretrained(a.tok,local_files_only=True,trust_remote_code=False)
    text='\n\n'.join(pq.read_table(a.train,columns=['text'])['text'].to_pylist())
    ids=np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    if len(ids)!=2811494:raise ValueError('tokenization drift')
    prior=json.loads(bound_bytes(a.old/'seal.json',SEAL,65536));seen=[]
    for k,v in prior.items():
        p=a.old/(k+'.npy')
        if sha256_file(p)!=v['file']:raise ValueError('bad exclusion IDs')
        seen.append(np.load(p,allow_pickle=False))
    spans=[(k*len(ids)//512-64,k*len(ids)//512+65) for k in range(1,512)]
    spans.extend((s,s+65) for s in prior['cal']['starts'])
    a.out.mkdir(mode=0o700); meta={}
    for name,count,seed in [('fit',32,620304),('gate',64,620305)]:
        starts,rows=stratified(ids,count,spans,seen,seed)
        p=a.out/(name+'.npy');np.save(p,rows,allow_pickle=False)
        meta[name]=dict(starts=starts,ids=sha256_file(p))
        seen.append(rows);spans.extend((s,s+65) for s in starts)
    p=a.out/'seal.json'
    with p.open('x') as f:json.dump(dict(panels=meta,source=TRAIN_SHA,old=SEAL),f,sort_keys=True)
    print('sealed',sha256_file(p),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tok','train','old','out'):p.add_argument(k,type=Path)
    freeze(p.parse_args())
