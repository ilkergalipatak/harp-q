"""Two independent sets of causal sequences, one FP32 dense weight at a time; no native projections."""
import argparse
from pathlib import Path
import numpy as np
import torch
from audit_compact_budget import bound,require
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from kv_shift_data import inputs,study
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,save


class PositionLinear(torch.nn.Module):
    def __init__(self,name,state):
        super().__init__();self.name=name;self.s=state

    def forward(self,x):
        s=self.s;s.names.append(self.name);flat=x.flatten(0,1)
        ix=s.positions[self.name.endswith(('.k_proj','.v_proj'))]
        out=None
        for precision,index in zip((2,3),ix,strict=True):
            v=s.one_matrix.linear(self.name,flat.index_select(0,index),precision)
            if out is None:out=v.new_empty((flat.shape[0],v.shape[-1]))
            out.index_copy_(0,index,v)
        return out.view(*x.shape[:2],-1)


@torch.inference_mode()
def run(a):
    if a.phase=='confirm' and not study(a.root,'cal',a.library)['gate']['pass']:
        raise ValueError('calibration gate failed: confirmation remains unscored')
    h,ids=inputs(a.root,a.phase);full=a.pilot/'full';bound(full/'receipt.json',RECEIPT_SHA)
    out=a.root/a.phase;out.mkdir(mode=0o700);device_settings()
    net,s,order=build(full,True,None,a.library)
    # First 32 independent rows are the control. Only K/V switch their W4
    # positions from first eight to last eight on the other 32 rows.
    s.positions={}
    for kv in (False,True):
        w4=torch.zeros((64,64),dtype=torch.bool,device='cuda')
        w4[:32,:8]=True
        if kv:w4[32:,56:]=True
        else:w4[32:,:8]=True
        s.positions[kv]=tuple(mask.flatten().nonzero().flatten() for mask in (w4,~w4))
    for name in order:
        parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,PositionLinear(name,s))
    x=torch.from_numpy(ids).cuda().repeat((2,1))
    result=net(input_ids=x[:,:64].contiguous(),use_cache=False);y=result.logits
    require(y.shape==(64,64,32000) and y.dtype==torch.float32 and torch.isfinite(y).all() and
            s.names==order and len(order)==224 and result.past_key_values is None,'invalid independent dense forward')
    scores=torch.nn.functional.cross_entropy(y.flatten(0,1),x[:,1:].reshape(-1),reduction='none').reshape(64,64)
    outputs={}
    for arm,z,nll in zip(('uniform','shift'),y.split(32),scores.split(32),strict=True):
        for filename,t in [(arm,z),(arm+'-nll',nll)]:np.save(out/(filename+'.npy'),t.cpu().numpy(),allow_pickle=False)
        outputs[arm]=dict(logits=sha256_file(out/(arm+'.npy')),nll=sha256_file(out/(arm+'-nll.npy')))
    save(out/'report.json',dict(phase=a.phase,inputs=h,receipt=RECEIPT_SHA,lib=sha256_file(a.library),
                               calls=len(order),device=torch.cuda.get_device_name(),outputs=outputs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','pilot','library'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--phase',choices=('cal','confirm'),required=True);run(p.parse_args())
