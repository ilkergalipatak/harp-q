"""Check that batched oracle branches retain independent weights, inputs and output order."""
import torch
from evaluate_mistral_mixed import MultiPrefixLinear, grouped_linear
from types import SimpleNamespace


if __name__=='__main__':
    torch.manual_seed(478)
    x=torch.randn(6*3,5,7,device='cuda')
    w={p:torch.randn(11,7,device='cuda') for p in (2,3)}
    for prefixes in [(2,3,3,2,3,2),(2,)*6,(3,)*6]:
        calls=[]
        def linear(z,p):
            calls.append(p);return z@w[p].T
        y=grouped_linear(x,prefixes,linear)
        target=torch.cat([z@w[p].T for p,z in zip(prefixes,x.chunk(6))])
        torch.testing.assert_close(y,target)
        assert calls==sorted(set(prefixes))
    name='model.layers.2.mlp.up_proj'
    state=SimpleNamespace(names=[],one_matrix=SimpleNamespace(linear=lambda n,z,p:z@w[p].T))
    schedules={'pair':[2,3],'plain':[]}
    op=MultiPrefixLinear(name,state,schedules,arms=('plain','pair','plain'))
    result=op(x[:9])
    torch.testing.assert_close(result,torch.cat([z@w[p].T for z,p in zip(x[:9].chunk(3),(2,3,2))]))
    assert state.names==[name]
    print('grouped and individually evaluated oracle branches agree: mixed, W4-only, W6-only')
