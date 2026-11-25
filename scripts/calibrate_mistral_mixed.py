"""Measure isolated and accumulated block error on TRAIN only; freeze both policies."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from harpq.integrity import sha256_file
from harpq.mistral_mixed import choose_blocks,stage_costs
from harpq.mistral_quality import RECEIPT_SHA
from mistral_mixed_inputs import device_settings,load_ids
from run_mistral_pilot import build,read,save
from run_mistral_quality import OriginalWeights


def hidden(output):
    return output[0] if isinstance(output,tuple) else output


def replace(output,x):
    return (x,*output[1:]) if isinstance(output,tuple) else x


def measure(root,pilot,library):
    config=pilot/'full'
    if sha256_file(config/'receipt.json')!=RECEIPT_SHA: raise ValueError('wrong receipt')
    catalog=config/'weights/manifest.json'
    if sha256_file(catalog)!=read(config/'receipt.json')['manifest_sha256']: raise ValueError('wrong catalog')
    cost=stage_costs(read(catalog)['matrices'])[0]
    device_settings()
    ids=torch.from_numpy(load_ids(root/'inputs','train')[:,:-1].copy()).cuda()
    gold=[]
    with torch.inference_mode(),ExitStack() as stack:
        net,state,order=build(config,True,None,library,oracle_source=OriginalWeights(pilot/'assets',stack))
        state.prefix=0
        for block in net.model.layers:
            stack.callback(block.register_forward_hook(lambda m,a,o: gold.append(hidden(o).detach())).remove)
        net.model(input_ids=ids,use_cache=False)
        if state.names!=order or len(gold)!=32: raise ValueError('incomplete original calibration')
    del net,state
    with torch.inference_mode():
        net,state,order=build(config,True,None,library); doubled=torch.cat([ids,ids])
        plan=dict(receipt_sha256=RECEIPT_SHA,protocol_sha256=sha256_file(root/'inputs/protocol.json'),
                  stage_cost_per_block=cost)
        for p in (2,3):
            local=[];free=[];state.names.clear();state.prefix=p
            def capture(i):
                def hook(module,args,out):
                    teacher,accum=hidden(out).chunk(2)
                    ref=gold[i]
                    den=ref.double().square().sum((1,2))
                    for dest,pred in ((local,teacher),(free,accum)):
                        dest.append(((pred.double()-ref).square().sum((1,2))/den).cpu().tolist())
                    # Reset only the first branch for the next block.
                    return replace(out,torch.cat([ref,accum]))
                return hook
            with ExitStack() as hooks:
                for i,block in enumerate(net.model.layers):
                    hooks.callback(block.register_forward_hook(capture(i)).remove)
                net.model(input_ids=doubled,use_cache=False)
            if (state.names!=order or any(np.shape(x)!=(32,16) or not np.isfinite(x).all() for x in (local,free))):
                raise ValueError('invalid measured block coverage or residuals')
            plan['w'+str(p*2)]=dict(local=local,accumulated=free)
            print('train: 32 blocks, prefix',p,flush=True)
    modes=dict(w4=[],w6=list(range(32)),stride8=list(range(0,32,4)),stride16=list(range(0,32,2)))
    for k in (8,16): modes['cal'+str(k)]=choose_blocks(plan['w4']['local'],plan['w6']['local'],k)
    plan['blocks']=modes
    save(root/'plan.json',plan)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','pilot','library'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();measure(a.root,a.pilot,a.library)
