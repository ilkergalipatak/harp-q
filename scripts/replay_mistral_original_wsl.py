"""Full original-checkpoint NLL portability control. No timing or compressed-model claim."""
from contextlib import ExitStack
import argparse
from hashlib import sha1
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers import MistralConfig,MistralForCausalLM
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.dense_gram import check_original_replay
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import SHARDS,names
from harpq.oracle_linear import OneMatrixOracle,OracleLinear
from screen_mistral_gram import GPU,PANEL,check

ARCHIVE='c159ef7df74ec8db5779350ec068570096dd95a7f7b2003e8f35ea8276c7dd86'


def original_config():
    values=dict(architectures=['MistralForCausalLM'],bos_token_id=1,eos_token_id=2,
                hidden_act='silu',hidden_size=4096,initializer_range=.02,intermediate_size=14336,
                max_position_embeddings=32768,model_type='mistral',num_attention_heads=32,
                num_hidden_layers=32,num_key_value_heads=8,rms_norm_eps=1e-5,rope_theta=10000.,
                sliding_window=4096,tie_word_embeddings=False,torch_dtype='bfloat16',
                transformers_version='4.34.0.dev0',use_cache=True,vocab_size=32000)
    raw=(json.dumps(values,sort_keys=True,indent=2)+'\n').encode()
    check(sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
          =='f4989f072a7f517d01d479eb1685c6e50e014f88','config differs from pinned git blob')
    cfg=MistralConfig.from_dict(values); cfg._attn_implementation='eager'
    return cfg


@torch.inference_mode()
def original_scores(model,inputs):
    cfg=original_config()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    idle=wsl.check_idle(GPU); wsl.verify_cuda_mask(GPU)
    with ExitStack() as stack:
        files={}
        for file,(n,h) in SHARDS.items():
            p=model/file
            check(p.stat().st_size==n and sha256_file(p)==h,'wrong original shard')
            shard=stack.enter_context(safe_open(p,framework='pt',device='cpu'))
            for k in shard.keys():
                check(k not in files,'duplicate tensor'); files[k]=shard
        proj,shared=names(True)
        check(set(files)==shared|{n+'.weight' for n in proj},'incomplete tensor inventory')
        class Original:
            max_dense_bytes=max(4*int(np.prod(files[n+'.weight'].get_slice(n+'.weight').get_shape())) for n in proj)
            def decode(self,name,prefix):
                check(prefix==0 and name in proj,'original projection only')
                k=name+'.weight'
                return files[k].get_tensor(k).float().numpy()
        with torch.device('meta'): net=MistralForCausalLM(cfg)
        state=SimpleNamespace(names=[],prefix=0,one_matrix=OneMatrixOracle(Original()))
        order=[n for n,_ in net.named_modules() if n in proj]
        check(len(order)==len(proj)==224,'wrong graph')
        for n in order:
            parent,k=n.rsplit('.',1)
            check(tuple(net.get_submodule(n).weight.shape)==tuple(files[n+'.weight'].get_slice(n+'.weight').get_shape()),n)
            setattr(net.get_submodule(parent),k,OracleLinear(n,state))
        for n in shared:
            parent,k=n.rsplit('.',1); w=files[n].get_tensor(n)
            owner=net.get_submodule(parent)
            check(getattr(owner,k).shape==w.shape,n)
            setattr(owner,k,torch.nn.Parameter(w.float().cuda(),requires_grad=False))
        net.model.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda'); net.eval()
        out=net(input_ids=torch.from_numpy(inputs.copy()).cuda(),use_cache=False)
        check(state.names==order and out.past_key_values is None and out.logits.shape==(*inputs.shape,32000),'wrong output')
        return (out.logits.cpu().numpy(),dict(gpu=GPU,idle=idle,shards=SHARDS,calls=len(order),
                    weights_buffer_bytes=state.one_matrix.weight_buffer.numel()*4))


def replay(a):
    archive=json.loads(bound_bytes(a.archive,ARCHIVE,1<<20))
    ids=np.load(BytesIO(bound_bytes(a.panel,PANEL[0],65536)),allow_pickle=False)
    check(ids.shape==(64,65) and ids.dtype==np.int64,'wrong panel')
    logits,meta=original_scores(a.model,ids[:,:-1])
    losses=token_losses(logits,ids[:,1:]).mean(axis=1)
    delta=check_original_replay(archive['arms']['original']['windows'],losses)
    result=dict(panel=PANEL[0],archive=ARCHIVE,**meta,targets=4096,max_window_nll_delta=delta,nll=float(losses.mean()),
                ppl=float(np.exp(losses.mean())),windows=losses.tolist())
    with a.out.open('x') as f: json.dump(result,f,sort_keys=True,allow_nan=False)
    print('original checkpoint',result['nll'],delta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','panel','archive','out'): p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU): replay(p.parse_args())
