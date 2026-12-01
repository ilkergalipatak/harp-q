"""Blind provenance only: no weights, model outputs, corpus excerpts or selection decisions."""
import argparse
from hashlib import sha1
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_deployment32 import ROWS
from harpq.mistral_mixed import TEST_SHA
from harpq.mistral_spec import TOKENIZER_FILES
from harpq.qconfirm import PANEL, SEAL, locked_panel, source_intervals
from harpq.wiki_document_roster import coverage, heading_offsets


def require(ok):
    if not ok:
        raise ValueError('WikiText source or evidence geometry mismatch')


def locate(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    require(sha256_file(a.parquet)==TEST_SHA and {p.name for p in a.tokenizer.iterdir()}==set(TOKENIZER_FILES))
    for name,pin in TOKENIZER_FILES.items():
        p=a.tokenizer/name
        if len(pin)==64:
            require(sha256_file(p)==pin)
        else:
            data=p.read_bytes()
            require(sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==pin)
    rows=pq.read_table(a.parquet,columns=['text'])['text'].to_pylist()
    text='\n\n'.join(rows)
    chars=heading_offsets(rows)
    require(len(rows)==4358 and len(chars)==60)
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,trust_remote_code=False)
    require(tok.is_fast)
    out=tok(text,add_special_tokens=False,truncation=False,return_offsets_mapping=True)
    ids=out.input_ids
    off=np.asarray(out.offset_mapping)
    require(len(ids)==334660 and off.shape==(len(ids),2) and (np.diff(off,axis=0)>=0).all() and
            (off[:,0]<off[:,1]).all() and off.min()>=0 and off.max()<=len(text))
    sealed=locked_panel(a.panels/'seal.json')
    panel=np.load(BytesIO(bound_bytes(a.panels/'ids.npy',PANEL,1<<20)),allow_pickle=False)
    source_intervals(np.asarray(ids),sealed['starts'],panel)
    cuts=[]
    for c in chars:
        i=int(np.searchsorted(off[:,0],c))
        require(not ((off[:,0]<c)&(off[:,1]>c)).any() and i<len(ids) and off[i,0]==c)
        # Independent check: tokenize the entire raw text preceding this heading.
        # Tokenization of that prefix must terminate at the very same token boundary.
        require(tok.encode(text[:c],add_special_tokens=False,truncation=False)==ids[:i])
        cuts.append(i)
    return dict(parquet=TEST_SHA,seal=SEAL,panel=PANEL,tokenizer=TOKENIZER_FILES,cuts=cuts+[len(ids)],
                raw_rows=len(rows),matched_windows=len(panel),prefix_checks=len(cuts))


def audit(a):
    v=json.loads(bound_bytes(a.raw,a.pin,4096))
    require((v['parquet'],v['seal'],v['panel'],v['tokenizer'])==(TEST_SHA,SEAL,PANEL,TOKENIZER_FILES) and
            (v['raw_rows'],v['matched_windows'],v['prefix_checks'])==(4358,512,60) and len(v['cuts'])==61 and
            v['cuts'][-1]==334660)
    seal=locked_panel(a.seal)
    return dict(raw=a.pin,documents=60,scored=False,
                **coverage(v['cuts'],seal['starts'],list(ROWS)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    w=sub.add_parser('locate')
    for k in ('parquet','tokenizer','panels'): w.add_argument(k,type=Path)
    w=sub.add_parser('audit');w.add_argument('raw',type=Path);w.add_argument('pin');w.add_argument('seal',type=Path)
    a=p.parse_args()
    print(json.dumps((locate if a.mode=='locate' else audit)(a),sort_keys=True,allow_nan=False))
