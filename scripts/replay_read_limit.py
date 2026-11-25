"""Uncapped dense oracle: different positions can retain different historical precision."""
import argparse
from pathlib import Path
import os
import numpy as np
import torch
from audit_compact_budget import read,bound,require
from audit_mistral_quality import IDS_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,save


class ScheduledDense(torch.nn.Module):
    def __init__(self,name,state):
        super().__init__();self.name=name;self.state=state

    def forward(self,x):
        state=self.state;state.names.append(self.name)
        # Distinct position spans are projected independently. Attention sees the
        # full causal sequence, with no cached KV and no native packet computation.
        return torch.cat([state.one_matrix.linear(self.name,x[:,lo:hi],p)
                          for lo,hi,p in state.dense_spans],dim=1)


def run(a):
    a.out.mkdir(mode=0o700)
    full=a.root/'fixtures/full'
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[1,:16].tolist()
    require(sha256_file(full/'receipt.json')==RECEIPT_SHA,'wrong package')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    reports={}
    with torch.inference_mode():
        net,state,order=build(full,True,None,a.library)
        for name in order:
            parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,ScheduledDense(name,state))
        for arm in ('readcap4','readcap2'):
            d=a.root/arm;s=read(d/'scope.json');u=read(d/'native.json')
            events=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
            tokens=[e[1] for e in events]
            require(s['rc']==0 and s['ids']==ids==u['ids'] and u['events']==events and len(tokens)==4,'wrong inputs')
            # Expected policy derived independently from model geometry, memory
            # and limit, not copied from the native choices that we are testing.
            spans=[(0,8,2),(8,19,3)] if arm=='readcap4' else [(0,19,2)]
            state.dense_spans=spans;state.names.clear()
            y=net(input_ids=torch.tensor([ids+tokens[:-1]],device='cuda'),use_cache=False)
            require(y.past_key_values is None and state.names==order and len(order)==224,'wrong dense forward')
            scores=y.logits[0].cpu().numpy()
            require(scores.shape==(19,32000) and np.isfinite(scores).all() and
                    scores[15:].argmax(-1).tolist()==tokens,'independent mixed-history greedy result changed')
            path=a.out/(arm+'.npy');np.save(path,scores,allow_pickle=False)
            reports[arm]=dict(tokens=tokens,spans=spans,scope=sha256_file(d/'scope.json'),logits=sha256_file(path))
    save(a.out/'report.json',dict(arms=reports,ids=ids,receipt=RECEIPT_SHA,library=sha256_file(a.library),
                                  device=torch.cuda.get_device_name()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','library','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
