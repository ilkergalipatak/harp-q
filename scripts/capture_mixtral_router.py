"""Offline RTX intervention: change only Q/K/V/O before the first Mixtral gate."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer, MixtralRotaryEmbedding

from audit_mixtral_panel import PANEL
from harpq.checkpoint_block import ATTN, BASE, SHARED
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mixtral_plan import FIRST, FIRST_SHA, FIRST_SIZE
from mistral_mixed_inputs import device_settings
from mixtral_panel_inputs import LIB, RECEIPT, load_panel
from prepare_mixtral_block import require, dump
from run_mixtral_block import dense_package, set_weight, setup


def through_gate(block, rotary, panel, groups):
    """Same eager HF causal attention/norm/gate; stop before any expert FFN."""
    zs, hs = [], []
    for sample in panel.split(1):
        pos, cache = 0, DynamicCache()
        for size in groups:
            x = sample[:, pos:pos+size].contiguous()
            t = torch.arange(pos, pos+size, device=x.device)
            mask = torch.zeros((size, pos+size), device=x.device, dtype=x.dtype).masked_fill_(
                torch.arange(pos+size, device=x.device)[None, :] > t[:, None], torch.finfo(x.dtype).min)
            att, _ = block.self_attn(hidden_states=block.input_layernorm(x), attention_mask=mask[None,None],
                                    position_embeddings=rotary(x,t[None]), position_ids=t[None],
                                    past_key_value=cache, cache_position=t, use_cache=True)
            h = block.post_attention_layernorm(x+att).reshape(size,-1)
            hs.append(h)
            zs.append(block.block_sparse_moe.gate(h))
            pos += size
        require(pos == 4 and cache.get_seq_length() == 4, 'wrong attention context')
    z = torch.cat(zs).reshape(16,4,8)
    require(z.dtype == panel.dtype and z.isfinite().all().item(), 'bad gate dtype or scores')
    return torch.cat(hs).reshape(16,4,-1), z, z.softmax(-1,dtype=torch.float32).topk(2).indices


@torch.inference_mode()
def run(a):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device_settings()
    require(torch.cuda.get_device_name() == 'NVIDIA GeForce RTX 4090' and
            torch.cuda.is_bf16_supported(), 'expected BF16-capable RTX 4090')
    require(a.shard.name == FIRST and a.shard.stat().st_size == FIRST_SIZE and
            sha256_file(a.shard) == FIRST_SHA and sha256_file(a.library) == LIB, 'source identity')
    ids, rows = load_panel(a.panel/'inputs', PANEL, a.ids)
    _, cfg, layout, shared, _ = setup(SimpleNamespace(package=a.package,receipt_sha=RECEIPT,kind='pretrained'))
    a.out.mkdir(mode=0o700)
    with torch.device('meta'):
        block = MixtralDecoderLayer(cfg, layer_idx=0)
    block.eval()
    rotary = MixtralRotaryEmbedding(cfg,device='cuda')
    x = torch.from_numpy(rows).cuda()
    crc = native_checksum(a.library)
    with safe_open(a.shard,framework='pt',device='cpu') as src:
        emb = src.get_slice('model.embed_tokens.weight')
        require(torch.equal(torch.cat([emb[i:i+1].float() for i in ids.ravel().tolist()]).reshape_as(x.cpu()),
                            torch.from_numpy(rows)), 'source input mismatch')
        for n in (*SHARED,*ATTN):
            w = src.get_tensor(n+'.weight')
            require(w.dtype == torch.bfloat16, 'expected source BF16')
            if n in SHARED:
                require(torch.equal(shared[n+'.weight'],w.float()), 'shared weights differ')
            set_weight(block,n,w.float(),layout)
    modules = {n:block.get_submodule(n.removeprefix(BASE)) for n in (*SHARED,*ATTN)}
    original = {n:m.weight for n,m in modules.items()}
    data = {}

    def capture(label, rows, groups):
        h,z,pair = through_gate(block,rotary,rows,groups)
        data[label+'_z'] = z.float().cpu().numpy()
        data[label+'_ids'] = pair.cpu().numpy()
        return h,z

    # Native BF16 source comparison, including a group-size sensitivity check.
    for m in modules.values():
        m.weight = torch.nn.Parameter(m.weight.bfloat16(),requires_grad=False)
    capture('bf16',x.bfloat16(),(3,1))
    capture('bf16_dense',x.bfloat16(),(4,))
    for n,m in modules.items():
        m.weight = original[n]
    h0,z0 = capture('source',x,(4,))
    for p in range(1,5):
        dense_package(block,a.package/'attention',ATTN,p,layout,crc)
        quant = {n:modules[n].weight for n in ATTN}
        for mask in range(1,16):
            for j,n in enumerate(ATTN):
                modules[n].weight = quant[n] if mask & (1<<j) else original[n]
            h,z = capture(f'p{p}m{mask}',x,(4,))
            if mask == 15:
                delta = h-h0
                gate = block.block_sparse_moe.gate
                predicted = torch.stack([gate(row) for row in delta])
                err = ((z-z0)-predicted).abs().amax(-1)
                require(err.max().item() < 1e-4, 'fixed gate does not explain observed logit shift')
                data[f'p{p}_residual'] = err.cpu().numpy()
                data[f'p{p}_input_rel'] = (delta.norm(dim=-1)/h0.norm(dim=-1)).cpu().numpy()
        print('completed attention interventions: W'+str(2*p),flush=True)
    path = a.out/'capture.npz'
    np.savez_compressed(path,**data)
    dump(a.out/'capture.json',dict(capture=sha256_file(path),panel=PANEL,receipt=RECEIPT,shard=FIRST_SHA,
         lib=LIB,device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
         mask_order='qkvo',bf16_groups=[3,1],control_groups=[4],tf32=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('package','panel','ids','library','shard','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    run(parser.parse_args())
