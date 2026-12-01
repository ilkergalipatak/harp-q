"""Freeze metadata and IDs offline, without model weights, translations or score files."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.marian_assets import verify_asset
from harpq.micro_teacher import PANELS
from harpq.mistral_document_reserve import roster
from harpq.mistral_spec import TOKENIZER_FILES
from harpq.physical_cohort import PROMPT_DEV,panel
from harpq.publication_assets import WMT


def freeze(source,tokenizer,dev,wiki,play,out):
    sourcepin=verify_asset(source,*WMT[2][source.name])
    if {p.name for p in tokenizer.iterdir()}!=set(TOKENIZER_FILES):raise ValueError('tokenizer inventory')
    for n,h in TOKENIZER_FILES.items():verify_asset(tokenizer/n,(tokenizer/n).stat().st_size,h)
    tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True,trust_remote_code=False)
    development=np.load(BytesIO(bound_bytes(dev,PROMPT_DEV,65536)),allow_pickle=False)
    if development.shape!=(64,65) or development.dtype!=np.int64:raise ValueError('wrong development geometry')
    prior=np.concatenate([development,panel(wiki,'wiki'),panel(play,'play')])
    segments=[]
    for line in source.read_text().splitlines():
        v=json.loads(line)
        if v['lp']!='en-de_DE' or type(v['is_bad_source'])!=bool or v['document_id'] is None:
            raise ValueError('unexpected publisher schema')
        if not v['is_bad_source'] and v['source'].strip():
            ids=tok.encode(v['source'].strip(),add_special_tokens=False)
            segments.append((str(v['document_id']),str(v['segment_id']),v['domain'],ids))
    split=roster(segments,prior)
    meta=dict(source=sourcepin,revision=WMT[1],tokenizer=TOKENIZER_FILES,blocklist={'dev':PROMPT_DEV,**PANELS},
              prior_rows=len(prior),score_files_opened=0,parts={})
    for k,records in split.items():
        dest=out/(k+'.json')
        with dest.open('x') as f:json.dump(records,f,ensure_ascii=False,separators=(',',':'))
        meta['parts'][k]=dict(documents=len(records),sha256=sha256_file(dest),domains=dict(Counter(r[2] for r in records)))
    with (out/'seal.json').open('x') as f:json.dump(meta,f,sort_keys=True,allow_nan=False)
    print(json.dumps(meta['parts'],sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','tokenizer','dev','wiki','play','out'):p.add_argument(k,type=Path)
    freeze(**vars(p.parse_args()))
