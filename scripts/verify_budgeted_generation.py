"""Induction check: replay native input IDs with independent per-position dense weights.

For a causal decoder, a full sequence forward is equivalent to incremental KV
if each position's K/V used its actual historical precision, not the last tier.
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from evaluate_mistral_mixed import grouped_linear
from harpq.integrity import sha256_file
from harpq.mistral_mixed import budget_arm,precision
from mistral_mixed_inputs import policies,device_settings
from run_mistral_pilot import build,read,save


class HistoricalLinear(torch.nn.Module):
    def __init__(self,name,state,sequence):
        super().__init__();self.name=name;self.state=state
        self.prefixes=[precision(name,blocks) for blocks in sequence]

    def forward(self,x):
        if x.shape[:2]!=(1,len(self.prefixes)):raise ValueError('bad autoregressive reference shape')
        self.state.names.append(self.name)
        return grouped_linear(x.transpose(0,1),self.prefixes,
                lambda z,p:self.state.one_matrix.linear(self.name,z,p)).transpose(0,1).contiguous()


def verify(root,pilot,lib,trial,out):
    modes,cost=policies(root,pilot)
    r=read(trial/'report.json');p=r['prompt_ids'];tokens=r['tokens'];ids=p+tokens[:-1]
    if (not p or not tokens or r['logits_sha256']!=sha256_file(trial/'logits.npy') or
            r['plan_sha256']!=sha256_file(root/'plan.json') or r['library_sha256']!=sha256_file(lib)
            or len(r['steps'])!=len(ids)):raise ValueError('wrong live evidence')
    seq=[];cap=256<<20
    for i,s in enumerate(r['steps']):
        before=[cap,cap] if i else [0,0]
        key,reads=budget_arm(r['budget'],bool(i),r['eligible']);n=64+len(modes[key])
        if ((s['before'],s['after'],s['arm'],s['expected_reads'])!=(before,[cap,cap],key,reads) or
                (s['counts']['requests'],s['counts']['ssd_physical'],s['counts']['weight_h2d'])
                 !=(cost[0]*n,reads,cost[1]*n-(267407360 if i else 0))):
            raise ValueError('incorrect budget decision or counters')
        seq.append(modes[key])
    device_settings()
    with torch.inference_mode():
        net,state,order=build(pilot/'full',True,None,lib)
        for name in order:
            parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,HistoricalLinear(name,state,seq))
        dense=net(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).logits[0].cpu().numpy()
    raw=np.load(trial/'logits.npy',allow_pickle=False)
    if (state.names!=order or raw.shape!=dense.shape or dense.shape!=(len(ids),32000) or
            not all(np.isfinite(x).all() and x[len(p)-1:].argmax(1).tolist()==tokens for x in (raw,dense))
            or not np.allclose(raw,dense,rtol=.002,atol=.002)):
        raise ValueError(f'dynamic decode parity failed, max abs={np.max(np.abs(dense-raw))}')
    out.mkdir(mode=0o700);np.save(out/'logits.npy',dense)
    save(out/'report.json',dict(inputs=ids,tokens=tokens,steps=len(ids),elements=int(raw.size),
         max_abs=float(np.max(np.abs(raw-dense))),dense_sha256=sha256_file(out/'logits.npy'),
         live_sha256=r['logits_sha256'],trial_sha256=sha256_file(trial/'report.json')))
    print(tokens,'verified with historical precision, max abs',float(np.max(np.abs(raw-dense))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','pilot','library','trial','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();verify(a.root,a.pilot,a.library,a.trial,a.output)
