from argparse import ArgumentParser
import json
from pathlib import Path
import os
import numpy as np
import torch
from budget_scope import cgroup
from granite_bf16_control import load_tensor,GPU
from granite_packet_device import device_weight
from harpq.anchor_native import CompactReader
from harpq.granite_progressive import BF16_INDEX,CRC_LIB,dense_weight,name_for
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum

SEAL="3ab7a5a0608053574f1749e59f9a8c80a81a4536a199fb130732180f838a9bcd"
PANEL="574e40c3b88df674e053c6ff3ba8d4f6fc63b478b1d436725ae0de2cf0410114"


def read(path,pin):
    if sha256_file(path)!=pin:raise ValueError("wrong "+path.name)
    return json.loads(path.read_bytes())


@torch.inference_mode()
def witness(a):
    cgroup(6)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU or torch.cuda.device_count()!=1:raise ValueError("GPU 0")
    inv=read(a.index,BF16_INDEX)["tensors"];meta=read(a.manifest,SEAL)["matrices"]
    if sha256_file(a.lib)!=CRC_LIB:raise ValueError("CRC library")
    r=CompactReader(a.pack,meta,checksum=native_checksum(a.lib));host=np.empty(r.max_payload,"u1")
    cells=[]
    for part in ("input","output"):
        name=name_for(0,0,part)
        w=load_tensor(a.assets,inv[f"model.layers.0.block_sparse_moe.{part}_linear.weight"],0).float().numpy()
        x=torch.from_numpy(np.random.default_rng(620413).normal(size=(4,w.shape[1])).astype("f4")).cuda().bfloat16()
        for depth in (1,2,3,4):
            d,f,h=r.load(name,depth,host)
            expected=min(depth,2) if a.fallback else depth
            if d!=expected:raise ValueError("unexpected actual depth")
            truth=torch.from_numpy(dense_weight(w,expected)).cuda().bfloat16()
            mat=device_weight(torch.from_numpy(host[:h].copy()).cuda()[None],*w.shape,d)[0]
            if (not torch.equal(truth.view(torch.int16),mat.view(torch.int16)) or
                    not torch.equal(x@truth.T,x@mat.T)):raise ValueError("packed weight/matmul mismatch")
            cells.append([part,depth,d,f,h,w.size])
    print(json.dumps(dict(cells=cells,seal=SEAL,pin=BF16_INDEX,gpu=GPU,fallback=a.fallback),sort_keys=True))


if __name__=="__main__":
    p=ArgumentParser()
    for k in ("index","assets","pack","manifest","lib"):p.add_argument(k,type=Path)
    p.add_argument("--fallback",action="store_true");witness(p.parse_args())
