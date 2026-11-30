"""Full K-coded vocabulary weights on device; no dense vocabulary matrix survives or is required."""
import torch
from k_anchor_device import expand
from harpq.k_anchor import WIDTH


class PackedAux(torch.nn.Module):
    def __init__(self,kind,shape,parts,lookup,*,project=None):
        super().__init__()
        self.rows,self.cols=shape;self.kind=kind;self.lookup=lookup
        widths=WIDTH[kind]
        if self.rows%128 or self.cols%256 or not 1<=len(parts)<=len(widths):raise ValueError('bad auxiliary geometry')
        for i,(p,w) in enumerate(zip(parts,widths[:len(parts)],strict=True)):
            if p.dtype!=torch.uint8 or p.shape!=(self.rows*self.cols//256,w):raise ValueError('bad packed plane')
            self.register_buffer(f'plane{i}',p,persistent=False)
        self.expanded_rows=self.peak_rows=0
        self.project=project
        self.fused_calls=0

    def forward(self,x):
        parts=list(self.buffers());g=self.cols//256
        if self.lookup:
            ids=x.reshape(-1);out=torch.empty((ids.numel(),self.cols),device=x.device,dtype=torch.float32)
            for at in range(0,len(ids),128):
                take=ids[at:at+128];n=len(take)
                selected=[p.reshape(self.rows,-1).index_select(0,take).reshape(-1,p.shape[1]) for p in parts]
                out[at:at+n]=expand(self.kind,selected).reshape(n,self.cols)
                self.expanded_rows+=n;self.peak_rows=max(self.peak_rows,n)
            return out.reshape(*x.shape,self.cols)
        if self.project is not None and x.shape[-1]==self.cols and x.numel()==self.cols:
            y=self.project(self.kind,parts,self.rows,self.cols,x.contiguous())
            self.fused_calls+=1
            return y
        out=x.new_empty((*x.shape[:-1],self.rows))
        for at in range(0,self.rows,128):
            dense=expand(self.kind,[p[at*g:(at+128)*g] for p in parts]).reshape(128,self.cols)
            out[...,at:at+128]=torch.nn.functional.linear(x,dense)
            self.expanded_rows+=128;self.peak_rows=max(self.peak_rows,128)
        return out
