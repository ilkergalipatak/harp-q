"""Frozen block-0 E6 x E2 x gate pair, followed by live block-1 attention and router."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import ATTN, BASE, MOE, checkpoint_calls, expert_names
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_depth import layer_keys, new_panel
from harpq.mixtral_plan import CONFIG_SHA, FIRST, FIRST_SHA, FIRST_SIZE, INDEX_SHA
from harpq.mixtral_route_terms import expert62_cube
from mistral_mixed_inputs import device_settings
from mixtral_token29 import GPU, PINS, POS
from mixtral_token29_block0 import archive, empty, endpoint, moe, packet_block
from mixtral_token29_route import host
from prepare_mixtral_block import dump, geometry, require

PRIOR = 'eaa126acd42361deea88476af81941a25502a7641307ac22706638be1c1401f4'
IDS = (6, 2)


def coefficients(logits, reference):
    np.testing.assert_array_equal(host(logits.flatten()), reference['router'][POS])
    weights, ids = logits.reshape(1, 8).softmax(-1, dtype=torch.float32).topk(2, dim=-1)
    require(ids[0].tolist() == list(IDS) == reference['top2'][POS].tolist(), 'not the bound expert pair')
    return (weights / weights.sum(-1, keepdim=True)).flatten()


def checked_components(vectors, weights, expert_dtype, expected):
    require(all(v.shape == (1, 4096) and v.dtype == expert_dtype and v.is_cuda and v.isfinite().all()
                for v in vectors) and weights.shape == (2,), 'bad raw experts or coefficients')
    parts = (*vectors, weights.to(expert_dtype))
    # Compare with the native arithmetic before promoting these three factors to FP32.
    native = vectors[1] * parts[2][1] + vectors[0] * parts[2][0]
    np.testing.assert_array_equal(host(native.flatten()), expected)
    return tuple(v.float() for v in parts)


@torch.inference_mode()
def run(args):
    wsl.check_idle(GPU)
    wsl.verify_cuda_mask(GPU)
    device_settings()
    require(torch.cuda.device_count() == 1 and torch.__version__ == '2.7.1+cu126' and
            sha256_file(args.lib) == wsl.TRACE_SHA, 'runtime identity')
    prior = json.loads(bound_bytes(args.prior/'result.json', PRIOR, 65536))
    require((prior['case'], prior['position'], prior['token_id']) == (1, POS, 28723) and
            sha256_file(args.prior/'terms.npz') == prior['terms_sha256'], 'wrong prior data')
    with np.load(args.prior/'terms.npz', allow_pickle=False) as saved:
        terms = dict(saved)
    def gpu(name):
        return torch.from_numpy(terms[name]).cuda().reshape(1, 1, 4096)
    panel = new_panel(args.panel)[1]
    pins = json.loads(bound_bytes(args.packs/'pins.json', PINS, 65536))
    cfgdict = json.loads(bound_bytes(args.meta/'config.json', CONFIG_SHA, 65536))
    index = json.loads(bound_bytes(args.meta/'index.json', INDEX_SHA, 4 << 20))['weight_map']
    keys, layout = layer_keys(index, 0), geometry(cfgdict)
    cfg = MixtralConfig.from_dict(cfgdict)
    cfg._attn_implementation = 'eager'
    rotary = MixtralRotaryEmbedding(cfg, device='cuda')
    require(int(panel[POS]) == 28723 and args.first.name == FIRST and args.first.stat().st_size == FIRST_SIZE
            and sha256_file(args.first) == FIRST_SHA, 'source identity')
    bf = empty(cfg)
    with safe_open(args.first, framework='pt', device='cpu') as f:
        emb = f.get_slice('model.embed_tokens.weight')
        require(emb.get_shape() == [32000, 4096] and emb.get_dtype() == 'BF16', 'embedding geometry')
        rows = torch.cat([emb[i:i+1] for i in panel.tolist()]).float()
        digest = sha256(rows.numpy().tobytes()).hexdigest()
        np.testing.assert_array_equal(rows[POS].numpy(), terms['embedding'])
        for name in (BASE+'post_attention_layernorm', MOE+'gate', *expert_names(6), *expert_names(2)):
            w = f.get_tensor(keys[name+'.weight'])
            require(w.dtype == torch.bfloat16 and tuple(w.shape) == layout[name], 'BF16 source geometry')
            bf.get_submodule(name.removeprefix(BASE)).weight = torch.nn.Parameter(w.cuda(), False)
    embed = gpu('embedding')
    bf_res = embed.bfloat16() + gpu('bf_attention').bfloat16()
    bf_z = bf.post_attention_layernorm(bf_res).reshape(1, -1)
    data0, _ = archive(args.evidence, 'bf16', digest)
    bf_probs = coefficients(bf.block_sparse_moe.gate(bf_z), data0)
    bf_parts = checked_components([bf.block_sparse_moe.experts[i](bf_z) for i in IDS],
                                  bf_probs, torch.bfloat16, terms['bf_experts'])
    np.testing.assert_array_equal(host((bf_res+gpu('bf_experts').bfloat16()).flatten()), data0['hidden'][POS])
    raw = dict(bf_e6=host(bf_parts[0].flatten()), bf_e2=host(bf_parts[1].flatten()))
    results = {}
    for arm in ('trace33', 'trace32'):
        data0, data1 = archive(args.evidence, arm, digest)
        a = gpu(arm+'_attention')
        residual = embed + a  # common to every cell for this arm
        with packet_block(cfg, layout, args.base_package, pins[0], args.lib, arm) as (b0, sa, se):
            captured = {}
            def hook(i):
                def save(_module, _input, output):
                    require(i not in captured, 'duplicate expert forward')
                    captured[i] = output.clone()
                return save
            with ExitStack() as hooks:
                for i in IDS:
                    module = b0.block_sparse_moe.moe.experts[i]
                    hooks.callback(module.register_forward_hook(hook(i)).remove)
                mixture, logits, ids = moe(b0, embed, a)
            require(ids == list(IDS) and not sa.names and se.names == [
                n for n, _ in checkpoint_calls([ids]) if n not in ATTN], 'unexpected packet call')
            np.testing.assert_array_equal(host(mixture.flatten()), terms[arm+'_experts'])
            np.testing.assert_array_equal(host((residual+mixture).flatten()), data0['hidden'][POS])
            q_probs = coefficients(logits, data0)
            q_parts = checked_components([captured[i] for i in IDS], q_probs, torch.float32, terms[arm+'_experts'])
        cubes = expert62_cube(q_parts, bf_parts)
        bf_round = expert62_cube(tuple(t.bfloat16() for t in q_parts), tuple(t.bfloat16() for t in bf_parts))
        require(torch.equal(cubes['000'], mixture.reshape(1, -1)) and
                torch.equal(bf_round['111'].float(), gpu('bf_experts').reshape(1, -1)), 'mixture endpoints')
        with packet_block(cfg, layout, args.packs/'1', pins[1], args.lib, arm) as (b1, sa, se):
            def score(grid, natural=False):
                return {k: endpoint(b1, rotary, residual+m.float(), data1, natural=natural and k=='000')
                        for k, m in grid.items()}
            scores = score(cubes, True)
            sensitivity = score(bf_round)
            require(sa.names == list(ATTN)*16 and not se.names and not any(se.session.opens), 'wrong downstream calls')
        for current, previous in [(scores['000'], 'quantized'), (sensitivity['111'], 'fix_experts')]:
            require(current == prior['cells'][arm]['cells'][previous], 'previous endpoint mismatch')
        raw[arm+'_e6'], raw[arm+'_e2'] = [host(v.flatten()) for v in q_parts[:2]]
        results[arm] = dict(coefficients=q_probs.tolist(), cells=scores, rounded_mix=sensitivity)
    args.out.mkdir(mode=0o700)
    np.savez(args.out/'raw.npz', **raw)
    dump(args.out/'result.json', dict(protocol='block0-e6-e2-coeff', masks=['E6', 'E2', 'coefficients'],
         ids=IDS, bf_coefficients=bf_parts[2].tolist(), bf_before_cast=bf_probs.tolist(),
         gpu=GPU, torch=torch.__version__, token_id=28723, position=POS, case=1, previous=PRIOR,
         source=FIRST_SHA, script_sha256=sha256_file(Path(__file__)), raw_sha256=sha256_file(args.out/'raw.npz'),
         arms=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ('lib', 'meta', 'first', 'base-package', 'packs', 'panel', 'evidence', 'prior', 'out'):
        parser.add_argument('--'+n, required=True, type=Path)
    with wsl.gpu_lock(GPU):
        run(parser.parse_args())
