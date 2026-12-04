"""Small regression test on the pinned WSL Torch runtime; no data or weights."""
from types import SimpleNamespace
import torch
from transformers.models.mistral import modeling_mistral as hf
from score_odd_swap_probe import isolated_attention


def check():
    gen=torch.Generator().manual_seed(1634)
    def draw(heads):
        return torch.randn(2,heads,7,8,generator=gen)
    q,k,v,changed_k,changed_v=draw(4),draw(2),draw(2),draw(2),draw(2)
    module=SimpleNamespace(num_key_value_groups=2,training=False)
    bias=torch.triu(torch.full((7,7),torch.finfo(q.dtype).min),diagonal=1)[None,None]
    stock=lambda keys,vals: hf.eager_attention_forward(module,q,keys,vals,bias,scaling=.25)[0]
    run=lambda keys,vals: isolated_attention(k,v)(module,q,keys,vals,bias,scaling=.25)[0]
    torch.testing.assert_close(run(k,v),stock(k,v),atol=0,rtol=0)
    y=run(changed_k,changed_v)
    for p in range(7):
        kk,vv=k.clone(),v.clone()
        kk[:,:,p],vv[:,:,p]=changed_k[:,:,p],changed_v[:,:,p]
        torch.testing.assert_close(y[:,p],stock(kk,vv)[:,p],rtol=1e-5,atol=1e-6)
    print("7 independent substitutions and bit-identical unchanged attention passed")


if __name__=="__main__":
    check()
