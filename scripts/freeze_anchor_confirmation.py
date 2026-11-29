"""Produce two untouched test panels only after the independent training gate passed."""
import argparse,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from freeze_anchor_allocation import PLAY,TEST_SHA,TOKENIZER_FILES,checked_git_blob,historical_ranges
from harpq.anchor_confirmation import choose_panels
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from audit_anchor_blocks import SEAL,OLD_SEAL

GATE='1df3c2f8a4b133377cb40e18fe9e71e80b46bd173ef33ea8d79f4f5dac42c760'
CHOICE='7c9866e56c88f5b6e7fe8ccfe227d2797cd7ec16e6925be471f1feff250e464b'


def freeze(a):
    def bound(p,h):return json.loads(bound_bytes(p,h,1<<20))
    gate=bound(a.audit,GATE)
    if not gate['gate']['pass'] or gate['choice']!=CHOICE:raise ValueError('candidate not eligible')
    if sha256_file(a.test)!=TEST_SHA or sha256_file(a.play)!=PLAY:raise ValueError('corpus drift')
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(a.tok/n,h)
        elif sha256_file(a.tok/n)!=h:raise ValueError('tokenizer drift')
    tok=AutoTokenizer.from_pretrained(a.tok,local_files_only=True,trust_remote_code=False)
    def ids(text):return np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    wiki=ids('\n\n'.join(pq.read_table(a.test,columns=['text'])['text'].to_pylist()))
    play=ids(a.play.read_text(encoding='utf-8'))
    if len(wiki)!=334660:raise ValueError('tokenization drift')
    old=bound(a.old/'seal.json',OLD_SEAL);recent=bound(a.recent/'seal.json',SEAL)['panels']
    seen=[]
    for root,meta,field in [(a.old,old,'file'),(a.recent,recent,'ids')]:
        for k,v in meta.items():
            p=root/(k+'.npy')
            if sha256_file(p)!=v[field]:raise ValueError('exclusion source drift')
            seen.append(np.load(p,allow_pickle=False))
    def spans(k):return [(s,s+65) for s in old[k]['starts']]
    starts,rows=choose_panels(wiki,play,historical_ranges(a)+spans('wiki'),spans('play'),seen)
    a.out.mkdir(mode=0o700);meta={}
    for k,source in [('wiki',TEST_SHA),('play',PLAY)]:
        p=a.out/(k+'.npy');np.save(p,rows[k],allow_pickle=False)
        meta[k]=dict(file=sha256_file(p),starts=starts[k],source=source,gate=GATE,choice=CHOICE)
    p=a.out/'seal.json'
    with p.open('x') as f:json.dump(meta,f,sort_keys=True)
    print('sealed',sha256_file(p),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tok','test','play','old','recent','audit','w4','upper','mlp','e6','replica','out'):
        p.add_argument(k,type=Path)
    freeze(p.parse_args())
