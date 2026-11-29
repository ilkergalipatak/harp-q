"""Spot-check the first natural decode E6 in each arm against dense dequantized W4 and W6."""
import argparse
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from transformers import DynamicCache, MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import ATTN, expert_names
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mixtral_e6_residual import expert_depths
from harpq.mixtral_plan import CONFIG_SHA, FIRST_SHA
from harpq.mixtral_vo import stage
from mistral_mixed_inputs import device_settings
from mixtral_token29 import GPU, PINS
from mixtral_token29_block0 import empty, packet_block
from prepare_mixtral_block import dump, geometry, require
from run_mixtral_block import dense_package
from run_mixtral_e6_holdout import SEAL, STEPS, attend


@torch.inference_mode()
def run(a):
    wsl.check_idle(GPU); wsl.verify_cuda_mask(GPU); device_settings()
    require(sha256_file(a.lib)==wsl.TRACE_SHA and sha256_file(a.first)==FIRST_SHA,'changed sources')
    seal=json.loads(bound_bytes(a.panel/'seal.json',SEAL,65536))
    ids=np.load(BytesIO(bound_bytes(a.panel/'ids.npy',seal['ids'],1<<20)),allow_pickle=False)[0]
    cd=json.loads(bound_bytes(a.meta/'config.json',CONFIG_SHA,65536)); layout=geometry(cd)
    cfg=MixtralConfig.from_dict(cd); cfg._attn_implementation='eager'
    rotary=MixtralRotaryEmbedding(cfg,device='cuda')
    pin=json.loads(bound_bytes(a.packs/'pins.json',PINS,65536))[0]
    with safe_open(a.first,framework='pt',device='cpu') as f:
        tab=f.get_slice('model.embed_tokens.weight')
        emb=torch.cat([tab[int(i):int(i)+1] for i in ids])[None].float().cuda()
    report={}; captures={}
    for depth in (2,3):
        dense=empty(cfg)
        dense_package(dense,a.base_package/'experts/expert-6',expert_names(6),depth,layout,native_checksum(a.lib))
        for arm in ('trace33','trace32'):
            cache=DynamicCache(); cap=[]
            def save(_module,args,y):
                if len(y): cap.append((args[0].clone(),y.clone()))
            with ExitStack() as stack:
                b,att,ex=stack.enter_context(packet_block(cfg,layout,a.base_package,pin,a.lib,arm,retain_layer=True))
                ex.matrix_prefixes=expert_depths(depth==3)
                stack.callback(b.block_sparse_moe.moe.experts[6].register_forward_hook(save).remove)
                for pos,n in STEPS:
                    att.matrix_prefixes={k:stage(k,3 if not pos else int(arm[-1])) for k in ATTN}
                    z=attend(b,rotary,emb[:,pos:pos+n].contiguous(),cache,pos)
                    cap.clear(); _,gate=b.block_sparse_moe(b.post_attention_layernorm(z))
                    route=gate.float().softmax(-1).topk(2).indices.tolist()
                    if pos and 6 in route[0]:
                        require(len(cap)==1 and cap[0][0].shape==(1,4096),'bad routed sample')
                        h,y=cap[0]
                        expected=dense.block_sparse_moe.experts[6](h)
                        torch.testing.assert_close(y,expected,rtol=2e-3,atol=2e-3)
                        report[f'{arm}-{depth}']=dict(pos=pos,route=route[0],
                            max_abs=(y-expected).abs().max().item(),norm=(y-expected).norm().item())
                        if depth==2: captures[arm]=(pos,h,y)
                        else:
                            old,hh,yy=captures[arm]
                            require(old==pos and torch.equal(h,hh) and not torch.equal(y,yy),
                                    'not a W6-only change on the same real input')
                        break
                else: raise ValueError('expected a natural E6 in first window')
    dump(a.out,report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('lib','meta','first','base-package','packs','panel','out'):
        p.add_argument('--'+n,type=Path,required=True)
    with wsl.gpu_lock(GPU):
        run(p.parse_args())
