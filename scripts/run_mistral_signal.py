"""Causal score path: shared eight-token W4 history, independently placed residuals after it."""
import argparse
from pathlib import Path
import numpy as np
import torch
from calibrate_mistral_mixed import hidden
from harpq.causal_prompt_policy import token_signal
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_signal import ARMS,WARM,prefix
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,read,save

PROTOCOL='9681bdb9e7091b160c159d34de9e7bcc8394e9bbd9f3bb3ee3f367c14e4ae82d'


class TemporalLinear(torch.nn.Module):
    def __init__(self,name,state,arms):
        super().__init__();self.name=name;self.state=state
        self.suffix=tuple(prefix(k,name) for k in arms)

    def forward(self,x):
        self.state.names.append(self.name);rows,time,width=x.shape
        if rows%len(self.suffix) or time<=WARM:raise ValueError('invalid branch/time layout')
        projected=lambda z,p:self.state.one_matrix.linear(self.name,z,p)
        if 3 not in self.suffix:return projected(x,2)
        # All warm positions use W4, including those in later W6 branches.
        arms=np.repeat(np.array(self.suffix),rows//len(self.suffix))
        mask=(arms[:,None]==3)&(np.arange(time)[None,:]>=WARM)
        flat=x.reshape(rows*time,width);out=None
        for p,take in ((2,~mask),(3,mask)):
            idx=torch.from_numpy(np.flatnonzero(take)).to(x.device)
            y=projected(flat.index_select(0,idx),p)
            if out is None:out=y.new_empty((rows*time,y.shape[-1]))
            out.index_copy_(0,idx,y)
        return out.view(rows,time,-1)


def input_ids(root,phase):
    p=root/'inputs/protocol.json'
    if sha256_file(p)!=PROTOCOL:raise ValueError('changed input protocol')
    if phase!='fit':
        r=read(root/'fit.json')
        if r['phase']!='fit' or r['protocol']!=PROTOCOL:raise ValueError('missing fit decision')
    if phase=='confirm':
        g=read(root/'gate.json')
        if g['decision']['passed'] is not True or g['fit_sha256']!=sha256_file(root/'fit.json'):
            raise ValueError('confirmation withheld by signal gate')
    f=root/'inputs'/(phase+'.npy')
    if sha256_file(f)!=read(p)['phases'][phase]['sha256']:raise ValueError('changed IDs')
    a=np.load(f,allow_pickle=False)
    if a.shape!=(32,129) or a.dtype!=np.int64:raise ValueError('wrong windows')
    return a


def run(root,pilot,lib,phase):
    ids=input_ids(root,phase)
    if sha256_file(pilot/'full/receipt.json')!=RECEIPT_SHA:raise ValueError('wrong model')
    keys=ARMS if phase=='fit' else ARMS[:4]
    device_settings();dest=root/phase;dest.mkdir(mode=0o700)
    with torch.inference_mode():
        net,state,order=build(pilot/'full',True,None,lib);x=torch.from_numpy(ids).cuda()
        for name in order:
            parent,key=name.rsplit('.',1)
            setattr(net.get_submodule(parent),key,TemporalLinear(name,state,keys))
        def observe(module,args,ret):
            h=hidden(ret)[:,:WARM].contiguous();base=h[:32]
            if any(not torch.allclose(z,base,rtol=2e-5,atol=2e-5) for z in h.chunk(len(keys))):
                raise ValueError('branch changed prompt history')
            for n,v in [('warm_hidden',base),('token_signal',token_signal(base))]:
                np.save(dest/(n+'.npy'),v.cpu().numpy(),allow_pickle=False)
        hook=net.model.layers[1].register_forward_hook(observe)
        print(phase,len(keys),'branches, 32 windows',flush=True)
        try:h=net.model(input_ids=x[:,:-1].contiguous().repeat(len(keys),1),use_cache=False).last_hidden_state
        finally:hook.remove()
        if state.names!=order or len(order)!=224:raise ValueError('incomplete model')
        for k,z in zip(keys,h.chunk(len(keys)),strict=True):
            y=net.lm_head(z);d=dest/k;d.mkdir()
            if y.dtype!=torch.float32 or y.shape!=(32,128,32000):raise ValueError('wrong logits')
            losses=torch.nn.functional.cross_entropy(y.flatten(0,1),x[:,1:].reshape(-1),reduction='none')
            np.save(d/'logits.npy',y.cpu().numpy());np.save(d/'nll.npy',losses.reshape(32,128).cpu().numpy())
            save(d/'report.json',dict(arm=k,phase=phase,protocol=PROTOCOL,receipt=RECEIPT_SHA,
                 calls=len(order),logits=sha256_file(d/'logits.npy'),nll=sha256_file(d/'nll.npy')))
        save(dest/'signal.json',{k:sha256_file(dest/(k+'.npy')) for k in ('warm_hidden','token_signal')})
    print(phase,'scores and prefix activations written',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','pilot','library'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--phase',choices=('fit','gate','confirm'),required=True)
    a=p.parse_args();run(a.root,a.pilot,a.library,a.phase)
