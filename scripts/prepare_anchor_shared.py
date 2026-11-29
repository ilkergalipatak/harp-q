"""Offline only: extract the original embedding/norm/head without any projection tensor."""
import argparse,json
from hashlib import sha256
from pathlib import Path
from safetensors import safe_open
import torch
from harpq.anchor_shared import shared_shapes,verified_bf16
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS


def prepare(model,out):
    out.mkdir(mode=0o700); shapes=shared_shapes();records={}
    for f,(size,h) in SHARDS.items():
        p=model/f
        if p.stat().st_size!=size or sha256_file(p)!=h:raise ValueError('incorrect source shard')
        with safe_open(p,framework='pt',device='cpu') as shard:
            for n in sorted(shapes.keys() & set(shard.keys())):
                t=shard.get_tensor(n)
                if n in records or t.dtype!=torch.bfloat16 or list(t.shape)!=shapes[n] or not t.is_contiguous():
                    raise ValueError('source shared tensor mismatch')
                raw=t.view(torch.uint16).numpy();digest=sha256(raw).hexdigest()
                with (out/n).open('xb') as dest:dest.write(memoryview(raw).cast('B'))
                verified_bf16(out/n,shapes[n],digest)
                records[n]=digest
                del raw,t
    if records.keys()!=shapes.keys():raise ValueError('incomplete shared inventory')
    p=out/'shared.json'
    with p.open('x') as f:json.dump(dict(format='HQRA-SHARED-1',sources=SHARDS,tensors=records),f,sort_keys=True)
    print(sha256_file(p),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['model','out']:p.add_argument(key,type=Path)
    a=p.parse_args();prepare(a.model,a.out)
