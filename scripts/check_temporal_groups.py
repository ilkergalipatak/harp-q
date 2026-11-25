"""Independent CUDA values for warm/suffix boundaries and no-future signal."""
from types import SimpleNamespace
import torch
from run_mistral_signal import TemporalLinear,token_signal


if __name__=='__main__':
    torch.manual_seed(78)
    x=torch.randn(6,13,11,device='cuda');w={p:torch.randn(7,11,device='cuda') for p in (2,3)}
    calls=[]
    def linear(name,z,p):
        calls.append(p);return z@w[p].T
    name='model.layers.0.self_attn.v_proj';s=SimpleNamespace(names=[],one_matrix=SimpleNamespace(linear=linear))
    op=TemporalLinear(name,s,['w4','attn','mlp'])
    gold=torch.empty((6,13,7),device='cuda')
    for i,row in enumerate(x):
        gold[i,:8]=row[:8]@w[2].T;gold[i,8:]=row[8:]@w[3 if 2<=i<4 else 2].T
    torch.testing.assert_close(op(x),gold);assert calls==[2,3] and s.names==[name]
    op=TemporalLinear(name,s,['w4','attn','mlp'],prompts=['head','w4','attn'])
    for i,row in enumerate(x):
        gold[i,:8]=row[:8]@w[2 if 2<=i<4 else 3].T
    torch.testing.assert_close(op(x),gold)
    before=token_signal(x[:,:8]);x[:,8:]=float('nan')
    torch.testing.assert_close(token_signal(x[:,:8]),before)
    torch.testing.assert_close(token_signal(torch.ones(3,8,20,device='cuda')),torch.ones(3,8,dtype=torch.float64,device='cuda'))
    print('GPU temporal projection and prompt-only signal match independent references')
