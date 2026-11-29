"""Independent text windows, from local assets only. No GPU/model results involved."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_depth import fresh_tokens
from harpq.mixtral_phase import PANEL

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','old','out'):p.add_argument(key,type=Path)
    a=p.parse_args()
    protocol=json.loads(bound_bytes(a.old/'protocol.json',PANEL,65536))
    old=np.load(BytesIO(bound_bytes(a.old/'ids.npy',protocol['files']['ids'],65536)),allow_pickle=False)
    file=a.source/'test.parquet'
    if sha256_file(file)!=protocol['test']:raise ValueError('wrong corpus')
    tok=AutoTokenizer.from_pretrained(a.source/'tok',local_files_only=True,trust_remote_code=False)
    words='\n\n'.join(pq.read_table(file,columns=['text'])['text'].to_pylist())
    corpus=np.asarray(tok.encode(words,add_special_tokens=False,truncation=False),dtype='i8')
    data=fresh_tokens(corpus,protocol['starts'],old)
    with a.out.open('xb') as f:np.save(f,data,allow_pickle=False)
    print(sha256_file(a.out))
