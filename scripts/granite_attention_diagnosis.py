"""Localize the first divergent attention boundary; never used by the native decoder."""
import argparse,math
from pathlib import Path
import numpy as np
import torch
from granite_dot_geometry import bf,simulate,seq,tree
from harpq.granite_shared import geometry
from harpq.integrity import sha256_file


def floats(bits):return (bits.astype("<u4")<<16).view("<f4")
def rounded(x):return floats(bf(x))
def t(x):return torch.from_numpy(np.ascontiguousarray(x)).cuda().bfloat16()


def run(bank,oracle,trace):
    if sha256_file(oracle)!="9c1c3ba3c712b73616bce85a30481dc03305edc13daad588d3f32f812d9e4b8a":
        raise ValueError("unknown reference")
    data=np.memmap(bank,dtype="<u2",mode="r");weights={};off=0
    for name,shape in geometry():
        n=math.prod(shape);weights[name]=data[off:off+n].reshape(shape);off+=n
    with np.load(oracle) as z:
        norm=floats(z["norm"].reshape(14,24,1024)[7:13,18]);ctx=floats(z["ctx"][12*24+18]).reshape(16,64)
    old=floats(np.fromfile(trace,"<u2").reshape(14,24,6,1024)[12,18,2]).reshape(16,64)
    vals={}
    for proj in ("q","k","v"):
        w=floats(weights["model.layers.18.self_attn."+proj+"_proj.weight"]);x=t(norm)
        ref=np.stack([torch.nn.functional.linear(row[None],t(w)).float().cpu().numpy()[0] for row in x])
        native=np.stack([floats(simulate(w*row,1,"linear","half")) for row in norm])
        print(proj,"gemv differences",(native!=ref).sum(1).tolist())
        vals[proj]=ref.reshape(6,-1,64)
    freq=1/(1500000**(torch.arange(0,64,2).float()/64))
    phase=torch.arange(6).cuda().float()[:,None]*freq.cuda()[None];cs=phase.cos().bfloat16().float().cpu().numpy()[:,None,:]
    sn=phase.sin().bfloat16().float().cpu().numpy()[:,None,:]
    def rotate(a):
        u,v=np.split(a,2,axis=-1)
        return rounded(np.concatenate((rounded(u*cs)-rounded(v*sn),rounded(v*cs)+rounded(u*sn)),axis=-1))
    q=rotate(vals["q"])[-1];k=rotate(vals["k"]).repeat(2,axis=1).transpose(1,0,2).copy()
    v=vals["v"].repeat(2,axis=1).transpose(1,0,2).copy()
    qk=q[:,None,:]*k
    s=t(q)[None,:,None]@t(k)[None].transpose(2,3)
    alpha=(s/64).float().softmax(-1).bfloat16()
    model=(alpha@t(v)[None]).float().cpu().numpy().reshape(16,64)
    print("reconstruction vs oracle",(model!=ctx).sum(),"first native mismatches",np.where((old!=ctx).any(1))[0].tolist())
    ref=s.float().cpu().numpy().reshape(16,-1)
    for label,dot in (("serial",seq(qk)),("four",tree(seq(qk.reshape(16,6,4,16)),True))):
        scores=rounded(rounded(dot)/64)
        exp=np.exp(scores-scores.max(axis=1,keepdims=True))
        gates=rounded(exp/exp.sum(axis=1,keepdims=True))
        parts=(gates[:,:,None]*v).transpose(0,2,1)
        print(label,"qk",int((rounded(dot)!=ref).sum()),"gates",int((gates!=alpha.float().cpu().numpy().reshape(16,-1)).sum()),
              "ctx_vs_reference",int((rounded(seq(parts))!=ctx).sum()),"ctx_vs_native",int((rounded(seq(parts))!=old).sum()))
    actual=alpha.float().cpu().numpy().reshape(16,-1);parts=(actual[:,:,None]*v).transpose(0,2,1)
    print("value reduction mismatch",np.argwhere(rounded(seq(parts))!=ctx).tolist()[:20])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("bank","oracle","trace"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
