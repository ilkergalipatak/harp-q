"""Seal previously unused WikiText windows before loading CUDA or any model."""
import argparse
import json
from io import BytesIO
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_depth import STARTS, fresh_tokens, new_panel
from harpq.mixtral_phase import PANEL
from harpq.mixtral_e6_holdout import select_windows


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','old','depth_panel','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--exclude-holdout',type=Path,help='freeze the second, outcome-blind clock replication panel')
    a=p.parse_args()
    old=json.loads(bound_bytes(a.old/'protocol.json', PANEL,65536))
    ids=np.load(BytesIO(bound_bytes(a.old/'ids.npy',old['files']['ids'],65536)),allow_pickle=False)
    parquet=a.source/'test.parquet'
    if sha256_file(parquet)!=old['test']: raise ValueError('wrong corpus')
    tok=AutoTokenizer.from_pretrained(a.source/'tok',local_files_only=True,trust_remote_code=False)
    text='\n\n'.join(pq.read_table(parquet,columns=['text'])['text'].to_pylist())
    corpus=np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype='i8')
    np.testing.assert_array_equal(fresh_tokens(corpus,old['starts'],ids),new_panel(a.depth_panel))
    excluded=[(s,65) for s in old['starts']]+[(s,62) for s in STARTS]
    seed=620291; extra={}
    if a.exclude_holdout:
        first_seal='88de50f757e301fc029001e7eeceacb193eea58a2bee87f2a456236ce7a8132a'
        seal=json.loads(bound_bytes(a.exclude_holdout/'seal.json',first_seal,65536))
        prior=np.load(BytesIO(bound_bytes(a.exclude_holdout/'ids.npy',seal['ids'],65536)),allow_pickle=False)
        coords,original=select_windows(corpus,excluded)
        if coords!=seal['starts']: raise ValueError('original coordinates changed')
        np.testing.assert_array_equal(original,prior)
        excluded.extend((s,38) for s in coords)
        seed=620295; extra=dict(holdout=first_seal,excluded_ranges=len(excluded))
    starts,rows=select_windows(corpus,excluded,seed=seed)
    a.out.mkdir(mode=0o700)
    with (a.out/'ids.npy').open('xb') as f: np.save(f,rows,allow_pickle=False)
    with (a.out/'seal.json').open('x') as f:
        json.dump(dict(starts=starts, ids=sha256_file(a.out/'ids.npy'), test=old['test'],
                       old=PANEL, previous=sha256_file(a.depth_panel), seed=seed,**extra),f,sort_keys=True)
    print(sha256_file(a.out/'seal.json'),flush=True)
