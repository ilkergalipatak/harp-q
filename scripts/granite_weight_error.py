"""Text-free relative error after casting dequantized weights back to BF16."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
import torch
from granite_bf16_control import load_tensor
from granite_prefix_witness import read
from harpq.granite_progressive import BF16_INDEX,dense_weight
from harpq.granite_intervals import interval,rtn,traffic


def measure(assets,index):
    inv=read(index,BF16_INDEX)["tensors"]
    methods=dict(legacy4=lambda w:dense_weight(w,2),legacy6=lambda w:dense_weight(w,3),
                 legacy8=lambda w:dense_weight(w,4),rtn6=lambda w:rtn(w,6))
    for g in (32,128):
        for d in (3,4):methods[f"i{2*d}g{g}"]=lambda w,g=g,d=d:interval(w,d,g)
    rows={}
    for part in ("input","output"):
        err=dict.fromkeys(methods,0.);energy=0.;count=0
        for i in range(24):
            for e in (0,31):
                w=load_tensor(assets,inv[f"model.layers.{i}.block_sparse_moe.{part}_linear.weight"],e).float().numpy()
                energy+=np.square(w,dtype="f8").sum();count+=1
                for k,fn in methods.items():
                    y=torch.from_numpy(fn(w)).bfloat16().float().numpy()
                    err[k]+=np.square(y-w,dtype="f8").sum()
        rows[part]=dict(count=count,relative_rms={k:float(np.sqrt(v/energy)) for k,v in err.items()})
    return dict(rows=rows,designed_bytes={f"{g}/{d}":traffic(d,g) for d in (3,4) for g in (32,128)})


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("assets",type=Path);p.add_argument("index",type=Path);a=p.parse_args()
    torch.set_num_threads(2);print(json.dumps(measure(a.assets,a.index),sort_keys=True))
