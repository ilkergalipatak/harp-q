"""Functional HQRA compact H2D path; dequantization materializes only active experts."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from harpq.anchor_packets import length
from harpq.granite_experts import expert_indices
from harpq.granite_progressive import name_for


def device_weight(raw,rows,cols,depth):
    """One or more experts at the same contiguous depth, stage-major then stripe-major."""
    count=len(raw);stripes=rows//128
    stages=[];pos=0
    for s in range(depth):
        width=length(cols,s)
        stages.append(raw[:,pos:pos+stripes*width].reshape(count,stripes,width))
        pos+=stripes*width
    if raw.dtype!=torch.uint8 or raw.shape[1]!=pos or not raw.is_cuda:
        raise ValueError("bad compact CUDA payload")
    scale=stages[0][:,:,:2*cols].contiguous().view(torch.float16).float().reshape(count,-1,1)
    shifts=torch.tensor([0,2,4,6],dtype=torch.uint8,device=raw.device)
    def digits(v):
        return ((v[...,None]>>shifts)&3).reshape(count,-1,128)
    hi=digits(stages[0][:,:,2*cols:])
    val=(hi&1).float()*4+(1 if depth==1 else digits(stages[1]))
    for s in range(2,depth):
        delta=digits(stages[s]).to(torch.int8)
        val+=torch.where(delta>=2,delta-4,delta)/(4 if s==2 else 16)
    return (torch.where(hi>=2,-scale,scale)*val).reshape(count,rows,cols).bfloat16()


class PackedExperts(nn.Module):
    decode_weight=staticmethod(device_weight)

    def __init__(self,reader,layer,part,depth,host):
        super().__init__()
        self.reader,self.layer,self.part,self.depth,self.host=reader,layer,part,depth,host
        self.trace=[]

    def requested_depth(self,expert):
        return self.depth

    def forward(self,x,sizes):
        ids=expert_indices(sizes);batch={};records=[];out=[None]*8
        for j,e in enumerate(ids):
            name=name_for(self.layer,e,self.part)
            depth,physical,used=self.reader.load(name,self.requested_depth(e),self.host[j])
            rows,cols=self.reader.index[name]["shape"]
            if x.shape!=(8,cols) or not x.is_cuda:
                raise ValueError("one routed GPU token required")
            records.append([e,depth,physical,used])
            batch.setdefault((depth,used),[]).append(j)
        for (depth,used),idx in batch.items():
            # Only real body bytes go to GPU, not 4096 padding or unused higher stages.
            cpu=np.ascontiguousarray(self.host[idx,:used])
            weight=self.decode_weight(torch.from_numpy(cpu).to(x.device),rows,cols,depth)
            for n,j in enumerate(idx):
                out[j]=F.linear(x[j:j+1],weight[n])
        self.trace.append(records)
        return torch.cat(out)
