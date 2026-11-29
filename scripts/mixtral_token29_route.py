"""Single-token block-0 skip x block-1 attention-output interventions; offline GPU 0."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import DynamicCache, MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer, MixtralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import ATTN, BASE, SHARED
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_depth import layer_keys, new_panel
from harpq.mixtral_route_terms import route_grid, route_oracle
from mistral_mixed_inputs import device_settings
from mixtral_token29 import GPU, PINS, POS, REPORTS, archived
from mixtral_vo_worker import bind
from prepare_mixtral_block import dump, geometry, require
from prepare_mixtral_depth import sources
from run_mixtral_block import set_weight

PREVIOUS = '30d0ff906cf77df84b98f09d8c6ebb016979af50875abccd2093d04ae467f037'


def host(x):
    return x.detach().float().cpu().numpy()


def attention(block, rotary, x, data, *, check_kv):
    cache = DynamicCache()
    def like(v):
        return torch.from_numpy(v).to(x).contiguous()
    cache.update(like(data['key'][:, :, :POS]), like(data['value'][:, :, :POS]), 0)
    pos = torch.tensor([POS], device=x.device)
    a, _ = block.self_attn(hidden_states=block.input_layernorm(x), position_embeddings=rotary(x, pos[None]),
                           attention_mask=x.new_zeros(1, 1, 1, POS+1), position_ids=pos[None],
                           past_key_value=cache, use_cache=True, cache_position=pos)
    # The optional rerun changes the current K/V, never the historical prefix.
    n = POS + int(check_kv)
    for tensor, k in [(cache.key_cache[0], 'key'), (cache.value_cache[0], 'value')]:
        require(tensor.shape[2] == POS+1 and torch.equal(tensor[:, :, :n], like(data[k][:, :, :n])),
                'KV replay drift')
    return a


def route(x, a, norm, gate):
    res = x + a
    z = norm(res)
    logits = gate(z.reshape(1, -1)).flatten()
    top = logits.float().softmax(0).topk(2).indices.tolist()
    return top, logits, res, z


@torch.inference_mode()
def run(args):
    wsl.check_idle(GPU)
    wsl.verify_cuda_mask(GPU)
    device_settings()
    require(torch.cuda.device_count() == 1 and torch.__version__ == '2.7.1+cu126' and
            sha256_file(args.lib) == wsl.TRACE_SHA, 'runtime identity')
    previous = json.loads(bound_bytes(args.previous/'result.json', PREVIOUS, 65536))
    require(previous['case'] == 1 and previous['position'] == POS and
            previous['token_id'] == int(new_panel(args.panel)[1, POS]) == 28723, 'wrong token')
    pins = json.loads(bound_bytes(args.packs/'pins.json', PINS, 65536))[1]
    package = args.packs/'1'
    receipt = json.loads(bound_bytes(package/'receipt.json', pins['receipt'], 65536))
    require(sha256_file(package/'shared.safetensors') == receipt['shared'], 'shared tensor digest')
    shared = load_file(package/'shared.safetensors')
    with ExitStack() as stack:
        index, files = sources(args.meta, args.first, args.second, stack)
        keys = layer_keys(index, 1)
        require(receipt['layer'] == 1 and receipt['source_keys'] == keys, 'wrong decoder block')
        cfgdict = json.loads((args.meta/'config.json').read_bytes())
        cfg = MixtralConfig.from_dict(cfgdict)
        cfg._attn_implementation = 'eager'
        rotary = MixtralRotaryEmbedding(cfg, device='cuda')
        layout = geometry(cfgdict)
        terms, natural, reruns = {}, {}, {}
        for arm in REPORTS:
            bf = arm == 'bf16'
            src, data = archived(args.evidence, arm)
            with torch.device('meta'):
                block = MixtralDecoderLayer(cfg, layer_idx=0).eval()
            with ExitStack() as sessions:
                if bf:
                    for name in (*ATTN, *SHARED):
                        key = keys[name+'.weight']
                        w = files[index[key]].get_tensor(key)
                        require(w.dtype == torch.bfloat16 and tuple(w.shape) == layout[name], 'weight geometry')
                        if name in SHARED:
                            require(torch.equal(w.float(), shared[name+'.weight']), 'gate or norm changed')
                        block.get_submodule(name.removeprefix(BASE)).weight = torch.nn.Parameter(w.cuda(), False)
                    gate = block.block_sparse_moe.gate
                    bf_norm, bf_gate = block.post_attention_layernorm, gate
                else:
                    for name in SHARED:
                        set_weight(block, name, shared[name+'.weight'], layout)
                    sa, se = bind(block, layout, receipt, SimpleNamespace(package=package, library=args.lib),
                                  sessions, int(arm[-1]), receipt_pin=pins['receipt'], table_pin=pins['table'])
                    gate = block.block_sparse_moe.moe.gate
                    fp_norm, fp_gate = block.post_attention_layernorm, gate
                x = torch.from_numpy(src).to(gate.weight).reshape(1, 1, -1)
                a = attention(block, rotary, x, data, check_kv=True)
                top, logits, residual, z = route(x, a, block.post_attention_layernorm, gate)
                require(top == data['top2'][POS].tolist() == previous['data'][arm]['observed_ids'], 'route drift')
                np.testing.assert_array_equal(host(logits), data['router'][POS])
                path = args.previous/(arm+'.npz')
                require(sha256_file(path) == previous['data'][arm]['vectors_sha256'], 'unbound previous vectors')
                with np.load(path, allow_pickle=False) as old:
                    for k, value in [('block_input', x), ('residual', residual), ('moe_input', z)]:
                        np.testing.assert_array_equal(host(value.flatten()), old[k])
                terms[arm] = (x.float(), a.float())
                natural[arm] = dict(top2=top, logits=host(logits).tolist())
                if not bf:
                    bx = terms['bf16'][0]
                    reruns[arm] = (bx, attention(block, rotary, bx, data, check_kv=False))
                    require(sa.names == list(ATTN)*2 and not se.names and not any(se.session.opens),
                            'unexpected projection or expert access')

    gamma, gate = host(fp_norm.weight), host(fp_gate.weight)
    evidence = {}
    vectors = {}
    for arm, (x, a) in terms.items():
        vectors[arm+'_block0'], vectors[arm+'_attention'] = host(x.flatten()), host(a.flatten())
    for arm in reruns:
        cells = route_grid(terms['bf16'], terms[arm])
        cells['recompute_attention_on_bf_input'] = reruns[arm]
        vectors[arm+'_recomputed_attention'] = host(reruns[arm][1].flatten())
        evidence[arm] = {}
        for cell, (x, a) in cells.items():
            top, logits, _, _ = route(x, a, fp_norm, fp_gate)
            control_top, _, _, _ = route(x.bfloat16(), a.bfloat16(), bf_norm, bf_gate)
            ref, parts = route_oracle(host(x.flatten()), host(a.flatten()), gamma, gate, cfg.rms_norm_eps)
            actual = host(logits)
            np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=2e-5)
            require(top == np.argsort(-ref)[:2].tolist(), 'GPU/FP64 top-2 mismatch')
            if cell == 'both':
                require(top == control_top == natural['bf16']['top2'], 'BF endpoint drift')
            if cell == 'quantized':
                np.testing.assert_array_equal(actual, natural[arm]['logits'])
            evidence[arm][cell] = dict(top2=top, logits=actual.tolist(), bf_math_top2=control_top,
                                       margin_3_minus_2=float(actual[3]-actual[2]), pre_rms_terms=parts)
    args.out.mkdir(mode=0o700)
    np.savez(args.out/'terms.npz', **vectors)
    dump(args.out/'result.json', dict(gpu=GPU, torch=torch.__version__, previous=PREVIOUS,
         reports=REPORTS, case=1, position=POS, token_id=28723, natural=natural, cells=evidence,
         epsilon=cfg.rms_norm_eps, terms_sha256=sha256_file(args.out/'terms.npz'),
         script_sha256=sha256_file(Path(__file__))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lib', 'meta', 'first', 'second', 'packs', 'panel', 'evidence', 'previous', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    with wsl.gpu_lock(GPU):
        run(parser.parse_args())
