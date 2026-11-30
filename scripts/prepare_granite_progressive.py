"""Offline: authenticate each publisher slice, emit progressive packets and a stripped core."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import numpy as np
from harpq.granite_experts import tensor_bytes
from harpq.granite_progressive import BF16_INDEX, CRC_LIB, name_for, write_matrix
from harpq.integrity import sha256_file
from harpq.publication_assets import GRANITE
from harpq.marian_assets import verify_asset


def prepare(a):
    import torch
    from harpq.mistral_packing import native_checksum
    if sha256_file(a.index)!=BF16_INDEX or sha256_file(a.lib)!=CRC_LIB:
        raise ValueError("wrong inventory or checksum library")
    crc=native_checksum(a.lib)
    inv=json.loads(a.index.read_bytes())["tensors"]
    pack=a.out/"pack";core=a.out/"core";pack.mkdir(mode=0o700);core.mkdir(mode=0o700)
    for k,v in GRANITE[2].items():
        if not k.endswith(".safetensors"):
            verify_asset(a.assets/k,*v);shutil.copyfile(a.assets/k,core/k)
    def original(k,e=None):
        row=inv[k];data=tensor_bytes(a.assets,row,e)
        if sha256(data).hexdigest()!=row[3][0 if e is None else e]:
            raise ValueError("changed publisher tensor")
        return data
    state={k:torch.frombuffer(bytearray(original(k)),dtype=torch.bfloat16).reshape(row[2])
           for k,row in inv.items() if len(row[2])!=3}
    torch.save(state,core/"shared.pt");del state
    def expert(args):
        i,e,part=args;name=name_for(i,e,part)
        k=f"model.layers.{i}.block_sparse_moe.{part}_linear.weight"
        bits=np.frombuffer(original(k,e),"<u2").astype("<u4")<<16
        w=bits.view("<f4").reshape(inv[k][2][1:])
        return name,write_matrix(pack,name,w,crc)
    index={}
    with ThreadPoolExecutor(4) as pool:
        for i in range(24):
            index.update(pool.map(expert,[(i,e,p) for e in range(32) for p in ("input","output")]))
            if i%6==5: print("complete layers",i+1,flush=True)
    seal=dict(bf16_index=BF16_INDEX,core=sha256_file(core/"shared.pt"),matrices=index)
    with (core/"pack.json").open("x") as f:json.dump(seal,f,sort_keys=True)
    print("seal",sha256_file(core/"pack.json"),sum(sum(v["size"]) for v in index.values()),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("assets","index","lib","out"):p.add_argument(k,type=Path)
    prepare(p.parse_args())
