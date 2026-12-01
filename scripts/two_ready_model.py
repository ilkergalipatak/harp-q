"""Serve ready lanes with separate real KV and a single compressed acquisition per projection."""
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.mistral import modeling_mistral as mistral


class LaneKV(DynamicCache):
    def __init__(self,lanes):
        super().__init__();self.lanes=lanes

    def get_seq_length(self,layer_idx=0):
        lengths={cache.get_seq_length(layer_idx) for cache in self.lanes}
        if len(lengths)!=1:raise ValueError('only equally positioned ready lanes may share a traversal')
        return lengths.pop()

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if len(key)!=len(value) or len(key)!=len(self.lanes):raise ValueError('KV lane count')
        # clone: a stopped request cannot keep its partner's KV backing storage alive.
        pairs=[c.update(k.clone(),v.clone(),layer_idx,cache_kwargs)
               for c,k,v in zip(self.lanes,key.split(1),value.split(1),strict=True)]
        return tuple(torch.cat(x) for x in zip(*pairs))


def split_attention(original):
    def run(module,query,key,value,mask,**kw):
        pairs=[original(module,q,k,v,None if mask is None else mask[0:1] if mask.size(0)==1 else mask[i:i+1],**kw)
               for i,(q,k,v) in enumerate(zip(query.split(1),key.split(1),value.split(1),strict=True))]
        return torch.cat([x for x,_ in pairs]),None
    return run


class ReadyProjector:
    def __init__(self,e):self.e=e

    def start(self):
        self.gates=None;self.records={};self.e.begin()

    def linear(self,n,x,prefix):
        return torch.cat(self.project_lanes(n,x.split(1),prefix))

    def project_lanes(self,n,lanes,prefix):
        e=self.e;i=int(n.split('.')[2]);buf,d=e.base.acquire(n,lanes[0],prefix)
        if d!=prefix[n]:raise ValueError('incomplete mandatory prefix')
        if not n.endswith('.up_proj'):
            if self.gates is not None:raise ValueError('unconsumed gate')
            if e.cellop is not None and n in e.cells:
                ys=[]
                for a in lanes:
                    ys.append(e.cellop(buf,a,*e.cells[n]['shape'],d))
                    e.down_calls.append([i,d])
            else:ys=[e.base.op(buf,a,*e.base.index[n]['shape'],d) for a in lanes]
            if n.endswith('.gate_proj'):self.gates=(i,[torch.nn.functional.silu(y) for y in ys])
            return ys
        if d!=2 or self.gates is None or self.gates[0]!=i:raise ValueError('missing actual W4 parent or gate')
        out=[];record=[];gates=self.gates[1];self.gates=None
        for a,g in zip(lanes,gates,strict=True):
            ys=[];ranks=[];bills=[];start=len(e.queue_bills)
            for pos in range(a.size(1)):
                ranked,ids,slot=e.decision(i,g[:,pos:pos+1])
                page,bill=e.pages(n,i,ids)
                ys.append(e.op(buf,page,slot,a[:,pos:pos+1].contiguous(),14336))
                ranks.append(ranked);bills.append(bill)
            out.append(torch.cat(ys,1).index_select(-1,e.inv[i]))
            record.append((np.stack(ranks),bills,e.queue_bills[start:]))
        self.records[i]=record
        return out
