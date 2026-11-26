"""Freeze two natural CLI prompts from held-out coordinates without reading any generated tokens."""
import argparse
from pathlib import Path

import numpy as np

from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE
from mlp_stream_pilot import PANEL, bound, read


def selection(data):
    require(data.shape==(64,65) and data.dtype.kind in 'iu','wrong frozen token array')
    return {f'w{row}':data[row,:16].tolist() for row in (15,47)}


def freeze(hold,out):
    from transformers import AutoTokenizer
    meta=read(bound(hold/'inputs/protocol.json',PANEL))
    source=bound(hold/'inputs/ids.npy',meta['files']['ids'])
    model=read(bound(WEIGHTS/'receipt.json',PACKAGE))
    for n,h in model['tokenizer_sha256'].items():bound(WEIGHTS/n,h)
    tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False);cases={}
    for key,ids in selection(np.load(source,allow_pickle=False)).items():
        text=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        actual=tok.encode(text,add_special_tokens=True)
        require(bool(text.strip()) and 9<=len(actual)<=24 and actual[0]==1 and 2 not in actual,
                'fixed natural window is not usable; do not select another')
        cases[key]=dict(text=text,source_ids=ids,cli_ids=actual)
    save(out,dict(panel=PANEL,source=sha256_file(source),model=PACKAGE,limit=16,cases=cases))
    print(sha256_file(out),flush=True)


def frozen(spec):
    path,pin=spec;v=read(bound(Path(path),pin))
    require(v['panel']==PANEL and v['model']==PACKAGE and v['limit']==16 and set(v['cases'])=={'w15','w47'},
            'wrong natural trial manifest')
    return ({k:(v['cases'][k]['text'],16) for k in ('w15','w47')},
            {k:v['cases'][k]['cli_ids'] for k in ('w15','w47')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('hold',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();freeze(a.hold,a.out)
