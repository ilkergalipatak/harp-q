"""Freeze only WikiText training subsets; no new confirmation text is opened."""
import argparse,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from freeze_k_tail import FIRST,SECOND,THIRD,TOKENIZER_FILES,TRAIN_SHA,checked_git_blob
from audit_k_tail import SEAL as FOURTH
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.anchor_allocation import stratified


def freeze(a,prior_hashes=(FIRST,SECOND,THIRD,FOURTH),seeds=(620321,620322)):
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(a.tokenizer/n,h)
        elif sha256_file(a.tokenizer/n)!=h:raise ValueError('tokenizer mismatch')
    if sha256_file(a.train)!=TRAIN_SHA:raise ValueError('wrong train corpus')
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,trust_remote_code=False)
    text='\n\n'.join(pq.read_table(a.train,columns=['text'])['text'].to_pylist())
    ids=np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    if len(ids)!=2811494:raise ValueError('wrong train tokens')
    spans=[(i*len(ids)//512-64,i*len(ids)//512+65) for i in range(1,512)]; seen=[]
    for path,digest in zip(a.prior,prior_hashes,strict=True):
        meta=json.loads(bound_bytes(path/'seal.json',digest,65536))
        for n,v in meta.get('panels',meta).items():
            p=path/(n+'.npy')
            if sha256_file(p)!=v.get('file',v.get('ids')):raise ValueError('old panel changed')
            seen.append(np.load(p,allow_pickle=False))
            if n not in ('wiki','play'):spans.extend((s,s+65) for s in v['starts'])
    a.out.mkdir(mode=0o700);seal={}
    for n,count,seed in [('fit',32,seeds[0]),('screen',64,seeds[1])]:
        starts,rows=stratified(ids,count,spans,seen,seed);seen.append(rows);spans.extend((s,s+65) for s in starts)
        p=a.out/(n+'.npy');np.save(p,rows,allow_pickle=False)
        seal[n]=dict(starts=starts,file=sha256_file(p),seed=seed,source=TRAIN_SHA)
    with (a.out/'seal.json').open('x') as f:json.dump(seal,f,sort_keys=True)
    print(sha256_file(a.out/'seal.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','tokenizer','out'):p.add_argument(k,type=Path)
    p.add_argument('prior',nargs=4,type=Path);freeze(p.parse_args())
