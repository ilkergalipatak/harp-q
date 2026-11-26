"""Freeze 16 text-derived four-position inputs and their real Mixtral embedding rows, offline."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from audit_mistral_quality import IDS_SHA
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_plan import FIRST, FIRST_SIZE, FIRST_SHA

RECEIPT='d5bb96f3f35d6da017624bf094fceccfd4899b536f9660117cf2d0e56982dd1b'
TABLE='015a29db4224bfff54d266e8405346d1dac76545132bd537e2303e31d99d5882'
LIB='5d92ec3a175023ba304b1db38530029b92a3ba19a2fb33e0db67a89c7473a574'


def select_ids(source):
    if source.shape!=(8,129) or source.dtype!=np.int64 or source.min()<0 or source.max()>=32000:
        raise ValueError('expected eight pinned vocabulary-ID windows')
    ids=np.stack([r[offset:offset+4] for r in source for offset in (16,80)])
    if len(set(map(tuple,ids.tolist())))!=16:raise ValueError('duplicate context')
    return ids


def prepare(ids_path,shard,out):
    import torch
    from safetensors import safe_open
    if shard.name!=FIRST or shard.stat().st_size!=FIRST_SIZE or sha256_file(shard)!=FIRST_SHA:
        raise ValueError('wrong first shard')
    ids=select_ids(np.load(BytesIO(bound_bytes(ids_path,IDS_SHA,32768)),allow_pickle=False))
    with safe_open(shard,framework='pt',device='cpu') as f:
        emb=f.get_slice('model.embed_tokens.weight')
        if emb.get_shape()!=[32000,4096] or emb.get_dtype()!='BF16':raise ValueError('wrong embeddings')
        rows=torch.cat([emb[i:i+1].float() for i in ids.ravel().tolist()]).reshape(16,4,4096).numpy()
    if not np.isfinite(rows).all():raise ValueError('nonfinite embedding')
    out.mkdir(mode=0o700)
    np.save(out/'rows.npy',rows,allow_pickle=False)
    with (out/'panel.json').open('x') as f:
        json.dump(dict(ids=ids.tolist(),source_ids=IDS_SHA,shard=FIRST_SHA,rows=sha256_file(out/'rows.npy')),
                  f,sort_keys=True)
    print(sha256_file(out/'panel.json'),flush=True)


def load_panel(folder,pin,ids_path):
    meta=json.loads(bound_bytes(folder/'panel.json',pin,8192))
    ids=select_ids(np.load(BytesIO(bound_bytes(ids_path,IDS_SHA,32768)),allow_pickle=False))
    rows=np.load(BytesIO(bound_bytes(folder/'rows.npy',meta['rows'],2<<20)),allow_pickle=False)
    if (meta['ids']!=ids.tolist() or meta['source_ids']!=IDS_SHA or meta['shard']!=FIRST_SHA or
            rows.shape!=(16,4,4096) or rows.dtype!=np.float32 or not np.isfinite(rows).all()):
        raise ValueError('unbound panel inputs')
    return ids,rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('ids','shard','out'):p.add_argument(n,type=Path)
    a=p.parse_args();prepare(a.ids,a.shard,a.out)
