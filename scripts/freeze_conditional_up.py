"""Freeze train-only histories by replaying the sealed exclusion chain. No model scoring."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from freeze_anchor_allocation import TRAIN_SHA,TOKENIZER_FILES,checked_git_blob
from harpq.anchor_allocation import stratified
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes

LAST='9edcb2e4e0bd663e839cc819c7bba6de658046903a9302b2457c0ec4f4be7757'
PATHS=('anchor-allocate.LRK8uR/panels','anchor-causal.jtPIT7/panels','anchor-causal.jtPIT7/confirmation/panels',
       'ktail.q0eNje/panels','kfill.lJ4jcW/panels','krank.kP7yli/panels','qgroup.SN39rm/panels',
       'qpredict.Nw7uUv/panels','qleaf.xD1fct/panels','qlang.1JZevn/panels','qswap.BHjozY/panels')


def freeze(root,out,after=None,after_b=None,after_c=None,after_d=None):
    src=root/'anchor-allocate.LRK8uR/train.parquet';tok=root/'input-recovery.Jcxe4w/tok'
    if sha256_file(src)!=TRAIN_SHA:raise ValueError('different train source')
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(tok/n,h)
        elif sha256_file(tok/n)!=h:raise ValueError('different tokenizer')
    tokenizer=AutoTokenizer.from_pretrained(tok,local_files_only=True,trust_remote_code=False)
    text='\n\n'.join(pq.read_table(src,columns=['text'])['text'].to_pylist())
    ids=np.asarray(tokenizer.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    if len(ids)!=2811494:raise ValueError('tokenizer drift')
    load=lambda p,h:json.loads(bound_bytes(p/'seal.json',h,65536))
    last=load(root/'qlayer.cxf0UF/micro-panels',LAST);spans=[(j*len(ids)//512-64,j*len(ids)//512+65) for j in range(1,512)]
    def add(starts):spans.extend((x,x+65) for x in starts)
    def check_rows(d,n,pin,starts):
        raw=bound_bytes(d/(n+'.npy'),pin,65536)
        import io
        if not np.array_equal(np.load(io.BytesIO(raw),allow_pickle=False),np.stack([ids[s:s+65] for s in starts])):
            raise ValueError('old window offsets do not reproduce its training tokens')
        add(starts)
    for name,h in zip(PATHS,last['prior'],strict=True):
        p=root/name;seal=load(p,h)
        for k,v in seal.get('panels',seal).items():
            if k not in ('wiki','play'):check_rows(p,k,v.get('file',v.get('ids')),v['starts'])
    add(load(root/'krequests.qsSTeu/panel',last['requests'])['sources']['train']['starts'])
    for name,pin in [('panels',last['after_first']),('micro-panels',LAST)]:
        p=root/'qlayer.cxf0UF'/name;seal=load(p,pin)
        if seal['source']!=TRAIN_SHA:raise ValueError('wrong historical split')
        check_rows(p,'dev',seal['panel'],seal['starts'])
    seed=620513
    if after is not None:
        previous=load(after,'39a368e904ff9a4bae61c935397b0921e10d7a1e5207ef647d9b53baaed75dd3')
        check_rows(after,'targets',previous['targets'],previous['starts']);seed=620514
    if after_b is not None:
        if after is None:raise ValueError('panel C must exclude both A and B')
        second=load(after_b,'48d199313b1032124b72536b81c6e4c5fdbb3a0300757c5cb10d6fe2a0e5bba7')
        check_rows(after_b,'targets',second['targets'],second['starts']);seed=620515
    if after_c is not None:
        if after_b is None:raise ValueError('panel D must exclude C')
        from harpq.split_purchase import SEAL_C
        third=load(after_c,SEAL_C);check_rows(after_c,'targets',third['targets'],third['starts']);seed=620516
    if after_d is not None:
        if after_c is None:raise ValueError('panel E must exclude D')
        from harpq.subband32 import SEAL_D
        fourth=load(after_d,SEAL_D);check_rows(after_d,'targets',fourth['targets'],fourth['starts']);seed=620517
    starts,rows=stratified(ids,64,spans,[],seed)
    out.mkdir(mode=0o700);np.save(out/'targets.npy',rows,allow_pickle=False)
    raw=rows[:,:64].astype('<i8').tobytes()
    with (out/'inputs.i64').open('xb') as f:f.write(raw)
    rec=dict(source=TRAIN_SHA,prior=LAST,excluded=len(spans),seed=seed,starts=starts,
             targets=sha256_file(out/'targets.npy'),inputs=sha256(raw).hexdigest())
    if after is not None:rec['after']=sha256_file(after/'seal.json')
    if after_b is not None:rec['after_b']=sha256_file(after_b/'seal.json')
    if after_c is not None:rec['after_c']=sha256_file(after_c/'seal.json')
    if after_d is not None:rec['after_d']=sha256_file(after_d/'seal.json')
    with (out/'seal.json').open('x') as f:json.dump(rec,f,sort_keys=True)
    print(sha256_file(out/'seal.json'),rec['inputs'],rec['targets'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    for k in ('after','after-b','after-c','after-d'):p.add_argument('--'+k,type=Path)
    a=p.parse_args();freeze(a.root,a.out,a.after,a.after_b,a.after_c,a.after_d)
