"""Sample fixed disjoint panels offline. No model execution and no previous losses."""
import argparse,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from freeze_anchor_allocation import historical_ranges, checked_git_blob, TOKENIZER_FILES, PLAY, TEST_SHA, TRAIN_SHA
from harpq.anchor_allocation import stratified
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from audit_anchor_allocation import SEAL as FIRST
from audit_anchor_blocks import SEAL as SECOND
from harpq.anchor_confirmation import SEAL as THIRD


def freeze(a):
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40:checked_git_blob(a.tok/n,h)
        elif sha256_file(a.tok/n)!=h:raise ValueError('tokenizer mismatch')
    tok=AutoTokenizer.from_pretrained(a.tok,local_files_only=True,trust_remote_code=False)
    sources={'fit':(a.train,TRAIN_SHA),'wiki':(a.test,TEST_SHA),'play':(a.play,PLAY)}
    spans={'fit':[(i*2811494//512-64,i*2811494//512+65) for i in range(1,512)],
           'wiki':historical_ranges(a),'play':[]}
    seen=[]
    for root,sha in [(a.first,FIRST),(a.second,SECOND),(a.third,THIRD)]:
        s=json.loads(bound_bytes(root/'seal.json',sha,1<<20))
        for key,v in s.get('panels',s).items():
            p=root/(key+'.npy')
            if sha256_file(p)!=v.get('ids',v.get('file')):raise ValueError('old panel changed')
            seen.append(np.load(p,allow_pickle=False))
            spans[key if key in ('wiki','play') else 'fit'].extend((at,at+65) for at in v['starts'])
    a.out.mkdir(mode=0o700);seal={}
    for key,count,seed in [('fit',32,620311),('wiki',64,620312),('play',64,620313)]:
        path,h=sources[key]
        if sha256_file(path)!=h:raise ValueError('wrong corpus')
        s=path.read_text(encoding='utf-8') if key=='play' else '\n\n'.join(pq.read_table(path,columns=['text'])['text'].to_pylist())
        ids=np.asarray(tok.encode(s,add_special_tokens=False,truncation=False),dtype='<i8')
        if key!='play' and len(ids)!={'wiki':334660,'fit':2811494}[key]:raise ValueError('corpus length')
        starts,rows=stratified(ids,count,spans[key],seen,seed);seen.append(rows)
        p=a.out/(key+'.npy');np.save(p,rows,allow_pickle=False)
        seal[key]=dict(file=sha256_file(p),source=h,seed=seed,starts=starts)
    with (a.out/'seal.json').open('x') as f:json.dump(seal,f,sort_keys=True)
    print(sha256_file(a.out/'seal.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','test','play','tok','first','second','third','w4','upper','mlp','e6','replica','out'):
        p.add_argument(k,type=Path)
    freeze(p.parse_args())
