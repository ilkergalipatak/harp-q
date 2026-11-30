"""Discriminate lane-wise FP32 reduction trees on synthetic BF16 probes, without model tensors."""
import argparse,itertools,json
from pathlib import Path
import numpy as np


def bf(x):
    bits=np.ascontiguousarray(x,dtype="<f4").view("<u4")
    return (bits+32767+((bits>>16)&1))>>16


def tree(x,reverse):
    while x.shape[-1]>1:
        m=x.shape[-1]//2
        x=x[...,:m]+x[...,m:] if reverse else x[...,::2]+x[...,1::2]
    return x[...,0]


def seq(x):
    y=np.zeros(x.shape[:-1],"f4")
    for i in range(x.shape[-1]):y+=x[...,i]
    return y


def simulate(a,v,style,warp):
    # One warp per row, observed in the independent PyTorch profiler.
    x=a.reshape(len(a),-1,32,v).transpose(0,2,1,3)
    if style=="linear":lane=seq(x.reshape(len(a),32,-1))
    elif style=="vector":lane=seq(seq(x))
    elif style=="across":lane=seq(seq(x.swapaxes(2,3)))
    elif style=="across_pair":lane=tree(seq(x.swapaxes(2,3)),False)
    elif style=="across_half":lane=tree(seq(x.swapaxes(2,3)),True)
    elif style=="pair_seq":lane=seq(tree(x,False))
    elif style=="half_seq":lane=seq(tree(x,True))
    return bf(tree(lane,warp=="half"))


def probe(seed,n):
    import torch
    rng=np.random.default_rng(seed)
    left=(rng.integers(1,16,(1024,n//2))*rng.choice([-1,1],(1024,n//2))*
          np.exp2(rng.integers(-9,21,(1024,n//2)).astype("f4"))).astype("f4")
    right=-left.copy();right[:,0]+=np.float32(.125)
    w=rng.permuted(np.concatenate((left,right),axis=1),axis=1)
    x=np.exp2(rng.integers(-2,3,n).astype("f4"))
    w=torch.from_numpy(w/x).to(device="cuda",dtype=torch.bfloat16);x=torch.from_numpy(x).to(device="cuda",dtype=torch.bfloat16)
    z=torch.nn.functional.linear(x[None],w).view(torch.uint16).cpu().numpy()[0]
    return w.float().cpu().numpy()*x.float().cpu().numpy(),z


def run(out):
    import torch
    torch.use_deterministic_algorithms(True)
    styles=("linear","vector","across","across_pair","across_half","pair_seq","half_seq")
    result={}
    for n in (512,1024):
        # Fit only on synthetic 1024-row probes, then evaluate survivors on an unseen seed.
        a,z=probe(781027,n)
        scores=[(int(np.sum(simulate(a,v,k,w)!=z)),v,k,w) for v,k,w in itertools.product((1,2,4,8,16),styles,("pair","half"))]
        best=min(row[0] for row in scores);test,ref=probe(520419,n)
        result[n]=dict(min_errors=best,final=[(v,k,w,int(np.sum(simulate(test,v,k,w)!=ref)))
                            for num,v,k,w in scores if num==best])
    with out.open("x") as f:json.dump(result,f,sort_keys=True)
    print(result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);run(p.parse_args().out)
