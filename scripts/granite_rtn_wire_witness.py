"""Physical prefix qualification with independently authenticated publisher expert slices."""
import argparse
from pathlib import Path
import numpy as np
import torch
from audit_granite_control import GPU,read,require
from granite_bf16_control import load_tensor
from granite_rtn_stream import MANIFEST,device_weight,open_reader
from granite_selected_cal import start
from harpq.granite_progressive import BF16_INDEX,name_for
from harpq.granite_rtn_mixed import midpoint
from prepare_marian_bands import save


@torch.inference_mode()
def run(a):
    start(a.assets,packed=True);inv=read(a.index,BF16_INDEX)["tensors"]
    _,reader=open_reader(a.manifest,a.pack,a.lib);buf=np.empty(reader.max_payload,"u1");cells=[]
    for l,e in ((0,0),(23,31)):
        for p in ("input","output"):
            name=name_for(l,e,p);entry=inv[f"model.layers.{l}.block_sparse_moe.{p}_linear.weight"]
            w=load_tensor(a.assets,entry,e).float().numpy()
            x=torch.from_numpy(np.random.default_rng(620413).normal(size=(4,w.shape[1])).astype("f4")).cuda().bfloat16()
            for depth in range(1,5):
                d,f,h=reader.load(name,depth,buf)
                require(d==(min(depth,2) if a.fallback else depth),"incorrect prefix admission")
                mat=device_weight(torch.from_numpy(buf[:h]).cuda()[None],*w.shape,d)[0]
                truth=torch.from_numpy(midpoint(w,d)).cuda().bfloat16()
                require(torch.equal(mat.view(torch.int16),truth.view(torch.int16)) and
                        torch.equal(x@mat.T,x@truth.T),"weight bits or dot product differ")
                cells.append([name,depth,d,f,h])
    save(a.out,dict(gpu=GPU,manifest=MANIFEST,source=BF16_INDEX,fallback=a.fallback,cells=cells))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("index","assets","manifest","pack","lib","out"):p.add_argument(k,type=Path)
    p.add_argument("--fallback",action="store_true");run(p.parse_args())
