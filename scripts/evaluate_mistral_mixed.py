"""Independent dense quality path. Group only rows requesting the same matrix prefix."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch

from harpq.integrity import sha256_file
from harpq.mistral_mixed import MODES,precision
from harpq.mistral_quality import RECEIPT_SHA
from mistral_mixed_inputs import device_settings,load_ids,policies
from run_mistral_pilot import build,save
from run_mistral_quality import OriginalWeights


def grouped_linear(x,prefixes,linear):
    if x.shape[0]%len(prefixes): raise ValueError('incomplete branch batch')
    inputs=x.chunk(len(prefixes),dim=0);out=[None]*len(prefixes)
    for p in sorted(set(prefixes)):
        indices=[i for i,v in enumerate(prefixes) if v==p]
        y=linear(torch.cat([inputs[i] for i in indices]),p)
        for i,value in zip(indices,y.chunk(len(indices)),strict=True):out[i]=value
    return torch.cat(out)


class MultiPrefixLinear(torch.nn.Module):
    def __init__(self,name,state,modes,*,arms=MODES):
        super().__init__()
        self.name=name;self.state=state;self.prefixes=tuple(precision(name,modes[m]) for m in arms)

    def forward(self,x):
        self.state.names.append(self.name)
        return grouped_linear(x,self.prefixes,lambda z,p:self.state.one_matrix.linear(self.name,z,p))


def measure(root,pilot,library,original):
    modes,cost=policies(root,pilot)
    device_settings()
    windows=load_ids(root/'inputs','test')
    with torch.inference_mode(),ExitStack() as stack:
        ids=torch.from_numpy(windows).cuda()
        source=OriginalWeights(pilot/'assets',stack) if original else None
        net,state,order=build(pilot/'full',True,None,library,oracle_source=source)
        arms=('original',) if original else MODES
        if original: state.prefix=0
        else:
            for name in order:
                parent,key=name.rsplit('.',1)
                setattr(net.get_submodule(parent),key,MultiPrefixLinear(name,state,modes))
        inputs=ids[:,:-1].contiguous().repeat(len(arms),1)
        hs=net.model(input_ids=inputs,use_cache=False,return_dict=True).last_hidden_state
        if state.names!=order or len(order)!=224: raise ValueError('incomplete block coverage')
        for arm,h in zip(arms,hs.chunk(len(arms)),strict=True):
            out=root/arm;out.mkdir(mode=0o700)
            logits=net.lm_head(h)
            if logits.shape!=(32,128,32000) or logits.dtype!=torch.float32 or not logits.isfinite().all().item():
                raise ValueError('invalid model logits')
            nll=torch.nn.functional.cross_entropy(logits.flatten(0,1),ids[:,1:].reshape(-1),
                                                  reduction='none').view(32,128)
            for name,value in [('logits',logits),('nll',nll)]:np.save(out/(name+'.npy'),value.cpu().numpy())
            save(out/'report.json',dict(arm=arm,calls=len(order),blocks=modes.get(arm),
                 receipt_sha256=RECEIPT_SHA,plan_sha256=sha256_file(root/'plan.json'),
                 ids_sha256=sha256_file(root/'inputs/test.npy'),nll_sha256=sha256_file(out/'nll.npy'),
                 logits_sha256=sha256_file(out/'logits.npy'),device=torch.cuda.get_device_name(),
                 torch_version=torch.__version__,cuda=torch.version.cuda))
            print(arm,'4096 targets',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','pilot','library'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--original',action='store_true');a=p.parse_args()
    measure(a.root,a.pilot,a.library,a.original)
