"""Score whole-model block combinations without changing any packed weights."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from evaluate_mistral_mixed import MultiPrefixLinear
from freeze_mistral_interactions import OLD_PLAN
from harpq.integrity import sha256_file
from harpq.mistral_interactions import arms,old_profile_ablation
from harpq.mistral_quality import RECEIPT_SHA
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,read,save
from run_mistral_quality import OriginalWeights

PROTOCOL='e096efaaeac2a09bcdc5e28c28aceff10fc8572af516fcd7005de9e6cab47d9b'


def setup(root,prior,phase):
    if sha256_file(root/'inputs/protocol.json')!=PROTOCOL or sha256_file(prior/'plan.json')!=OLD_PLAN:
        raise ValueError('unrecognized protocol or prior plan')
    split='search' if phase=='diagnose' else phase
    manifest=read(root/'inputs/protocol.json')['phases'][split]
    file=root/'inputs'/(split+'.npy')
    if sha256_file(file)!=manifest['ids_sha256']:raise ValueError('changed text')
    ids=np.load(file,allow_pickle=False)
    if phase=='search':return ids,arms()
    if phase=='diagnose':return ids,old_profile_ablation(read(prior/'plan.json')['blocks']['cal8'])
    selected=read(root/'search.json')
    if selected['protocol']!=PROTOCOL:raise ValueError('wrong selection protocol')
    if phase=='confirm':
        g=read(root/'gate.json')
        if not g['gate']['passed'] or g['search_sha256']!=sha256_file(root/'search.json'):
            raise ValueError('candidate failed or changed since the calibration gate')
    p=read(prior/'plan.json')['blocks']
    return ids,{'joint':arms()[selected['selection']['joint']],
                'additive':arms()[selected['selection']['additive']],
                'local':p['cal8'],'stride':p['stride8'],'w4':[],'w6':p['w6']}


def evaluate(root,pilot,prior,lib,phase,wave):
    if sha256_file(pilot/'full/receipt.json')!=RECEIPT_SHA:raise ValueError('wrong model')
    ids,modes=setup(root,prior,phase)
    if phase=='search' and wave in (0,1):
        keys=list(modes)[wave*19:(wave+1)*19]
    elif phase!='search' and wave==0:keys=list(modes)
    elif phase=='confirm' and wave==1:keys=['original']
    else:raise ValueError('unsupported wave')
    device_settings();original=keys==['original']
    with torch.inference_mode(),ExitStack() as stack:
        source=OriginalWeights(pilot/'assets',stack) if original else None
        net,state,order=build(pilot/'full',True,None,lib,oracle_source=source)
        if original:state.prefix=0
        else:
            for name in order:
                parent,key=name.rsplit('.',1)
                setattr(net.get_submodule(parent),key,MultiPrefixLinear(name,state,modes,arms=keys))
        x=torch.from_numpy(ids).cuda()
        inputs=x[:,:-1].contiguous().repeat(len(keys),1)
        print(phase,'wave',wave,'branches',len(keys),'windows',len(ids),flush=True)
        hs=net.model(input_ids=inputs,use_cache=False).last_hidden_state
        if state.names!=order or len(order)!=224:raise ValueError('incomplete model')
        dest=root/phase;dest.mkdir(exist_ok=True)
        for key,h in zip(keys,hs.chunk(len(keys)),strict=True):
            d=dest/key;d.mkdir(mode=0o700)
            y=net.lm_head(h)
            if y.shape!=(len(ids),128,32000) or y.dtype!=torch.float32:raise ValueError('wrong logits')
            loss=torch.nn.functional.cross_entropy(y.flatten(0,1),x[:,1:].reshape(-1),reduction='none')
            for n,a in [('logits',y),('nll',loss.view(len(ids),128))]:
                np.save(d/(n+'.npy'),a.cpu().numpy(),allow_pickle=False)
            save(d/'report.json',dict(phase=phase,arm=key,blocks=modes.get(key),protocol=PROTOCOL,
                 logits=sha256_file(d/'logits.npy'),nll=sha256_file(d/'nll.npy'),calls=len(order),
                 receipt=RECEIPT_SHA))
        print(phase,'wave',wave,'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior','pilot','library'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--phase',choices=('search','gate','confirm','diagnose'),required=True)
    p.add_argument('--wave',type=int,required=True)
    a=p.parse_args();evaluate(a.root,a.pilot,a.prior,a.library,a.phase,a.wave)
