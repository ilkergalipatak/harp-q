"""Exercise the actual per-request GPU feature latch, including failed forwards."""
import torch
from types import SimpleNamespace
from harpq.causal_prompt_policy import CausalPromptPolicy


if __name__=='__main__':
    layers=torch.nn.ModuleList(torch.nn.Identity() for _ in range(32));state=SimpleNamespace(prefix=1)
    rule=dict(cut=1.5,low='mid',high='stride',baseline='mid')
    with torch.inference_mode():
        policy=CausalPromptPolicy(rule)
        for sample,expected in (([1.,1.,1.,1.],'mid'),([2.,0.,0.,0.],'stride')):
            policy.reset();x=torch.tensor([[sample]],device='cuda')
            for kind in ('missing','duplicate','abort'):
                try:
                    with policy.step(layers,state):
                        if kind!='missing':layers[1](x)
                        if kind=='duplicate':layers[1](x)
                        if kind=='abort':raise RuntimeError('intentional failed forward')
                except (ValueError,RuntimeError):pass
                else:raise AssertionError('invalid step accepted')
                assert policy.steps==0 and state.prefix==1
            for t in range(10):
                visited=[]
                with policy.step(layers,state) as arm:
                    for layer in layers:
                        layer(x);visited.append(state.prefix)
                assert arm==('w4' if t<8 else expected)
                blocks=[] if t<8 else (list(range(12,20)) if expected=='mid' else list(range(0,32,4)))
                assert [i for i,p in enumerate(visited) if p==3]==blocks
                assert state.prefix==1 and policy.steps==t+1
            assert policy.feature_reads==1
    print('live prompt policy: exactly eight W4 steps; both placement branches; one scalar; reset/error recovery')
