"""Block-0 attention x MoE-output intervention; propagate each cell through block-1 attention."""
import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer, MixtralRotaryEmbedding

from audit_mixtral_phase import tensor_shapes
from audit_mixtral_vo import checked
from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import ATTN, BASE, SHARED, checkpoint_calls
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_depth import layer_keys, new_panel
from harpq.mixtral_plan import CONFIG_SHA, FIRST, FIRST_SHA, FIRST_SIZE, INDEX_SHA
from harpq.mixtral_route_terms import block0_grid, route_oracle
from mistral_mixed_inputs import device_settings
from mixtral_token29 import GPU, PINS, POS, REPORTS
from mixtral_token29_route import attention, host, route
from mixtral_vo_worker import bind
from prepare_mixtral_block import dump, geometry, require
from run_mixtral_block import set_weight

PRIOR = '41884d37ffcd3832e6039509f486df38e8eac74fd90b8e69fd78d8c78a983d38'


def archive(root, arm, embedding_hash):
    rep = json.loads(bound_bytes(root/arm/'report.json', REPORTS[arm], 65536))
    b0, b1 = rep['data'][5:7]
    require((rep['gpu'], rep['pins'], b0['case'], b0['layer'], b1['case'], b1['layer']) ==
            (GPU, PINS, 1, 0, 1, 1) and b0['input'] == embedding_hash and
            b1['input'] == b0['hashes']['hidden'], 'wrong token inputs or layer chain')
    return [checked(root/arm/f'1-{i}.npz', row, tensor_shapes(62)) for i, row in enumerate((b0, b1))]


def empty(cfg):
    with torch.device('meta'):
        return MixtralDecoderLayer(cfg, layer_idx=0).eval()


@contextmanager
def packet_block(cfg, layout, package, pin, lib, arm, *, retain_layer=False, e6_fit=False, cache_factory=None):
    receipt = json.loads(bound_bytes(package/'receipt.json', pin['receipt'], 65536))
    require(sha256_file(package/'shared.safetensors') == receipt['shared'], 'shared digest')
    shared = load_file(package/'shared.safetensors')
    block = empty(cfg)
    for n in SHARED:
        set_weight(block, n, shared[n+'.weight'], layout)
    with ExitStack() as sessions:
        sa, se = bind(block, layout, receipt, SimpleNamespace(package=package, library=lib),
                      sessions, int(arm[-1]), receipt_pin=pin['receipt'], table_pin=pin['table'],
                      retain_layer=retain_layer,e6_fit=e6_fit,cache_factory=cache_factory)
        block.eval()
        yield block, sa, se
        require(all(not owner.counts[k] for owner in (sa, se) for k in
                    ('fallback_projections', 'discarded_chunks')), 'incomplete projection')


def moe(block, embed, a):
    m, logits = block.block_sparse_moe(block.post_attention_layernorm(embed+a))
    ids = logits.flatten().float().softmax(0).topk(2).indices.tolist()
    return m, logits.flatten(), ids


def replay0(block, rotary, embed, data):
    a = attention(block, rotary, embed, data, check_kv=True)
    m, logits, ids = moe(block, embed, a)
    y = (embed+a)+m
    np.testing.assert_array_equal(host(y.flatten()), data['hidden'][POS])
    np.testing.assert_array_equal(host(logits), data['router'][POS])
    require(ids == data['top2'][POS].tolist(), 'block-0 route replay')
    return (a.float(), m.float()), y.float(), ids


def endpoint(block, rotary, x, data, *, natural):
    a = attention(block, rotary, x, data, check_kv=natural)
    gate, norm = block.block_sparse_moe.moe.gate, block.post_attention_layernorm
    ids, logits, _, _ = route(x, a, norm, gate)
    raw = host(logits)
    oracle, _ = route_oracle(host(x.flatten()), host(a.flatten()), host(norm.weight),
                             host(gate.weight), norm.variance_epsilon)
    np.testing.assert_allclose(raw, oracle, rtol=2e-5, atol=2e-5)
    require(ids == np.argsort(-oracle)[:2].tolist(), 'router FP64 check')
    if natural:
        np.testing.assert_array_equal(raw, data['router'][POS])
        require(ids == data['top2'][POS].tolist(), 'block-1 route replay')
    return dict(top2=ids, logits=raw.tolist(), margin_3_minus_2=float(raw[3]-raw[2]))


@torch.inference_mode()
def run(args):
    wsl.check_idle(GPU)
    wsl.verify_cuda_mask(GPU)
    device_settings()
    require(torch.cuda.device_count() == 1 and torch.__version__ == '2.7.1+cu126' and
            sha256_file(args.lib) == wsl.TRACE_SHA, 'wrong runtime')
    prior = json.loads(bound_bytes(args.prior/'result.json', PRIOR, 65536))
    require(prior['position'] == POS and prior['token_id'] == 28723, 'wrong prior case')
    pins = json.loads(bound_bytes(args.packs/'pins.json', PINS, 65536))
    cfgdict = json.loads(bound_bytes(args.meta/'config.json', CONFIG_SHA, 65536))
    index = json.loads(bound_bytes(args.meta/'index.json', INDEX_SHA, 4 << 20))['weight_map']
    keys = layer_keys(index, 0)
    layout = geometry(cfgdict)
    cfg = MixtralConfig.from_dict(cfgdict)
    cfg._attn_implementation = 'eager'
    rotary = MixtralRotaryEmbedding(cfg, device='cuda')
    panel = new_panel(args.panel)[1]
    require(int(panel[POS]) == 28723 and args.first.name == FIRST and
            args.first.stat().st_size == FIRST_SIZE and sha256_file(args.first) == FIRST_SHA, 'source identity')
    with safe_open(args.first, framework='pt', device='cpu') as f:
        emb = f.get_slice('model.embed_tokens.weight')
        require(emb.get_dtype() == 'BF16' and emb.get_shape() == [32000, 4096], 'embedding geometry')
        rows = torch.cat([emb[i:i+1] for i in panel.tolist()])
        digest = sha256(rows.float().numpy().tobytes()).hexdigest()
        embed = rows[POS].cuda().reshape(1, 1, -1)
        bf = empty(cfg)
        for n, shape in layout.items():
            w = f.get_tensor(keys[n+'.weight'])
            require(w.dtype == torch.bfloat16 and tuple(w.shape) == shape, 'bad BF16 source')
            bf.get_submodule(n.removeprefix(BASE)).weight = torch.nn.Parameter(w.cuda(), False)
    data0, _ = archive(args.evidence, 'bf16', digest)
    gold, bf_hidden, gold_ids = replay0(bf, rotary, embed, data0)
    common = embed.float()
    vectors = dict(embedding=host(common.flatten()), bf_attention=host(gold[0].flatten()),
                   bf_experts=host(gold[1].flatten()), bf_hidden=host(bf_hidden.flatten()))
    results = {}
    for arm in ('trace33', 'trace32'):
        data0, data1 = archive(args.evidence, arm, digest)
        with packet_block(cfg, layout, args.base_package, pins[0], args.lib, arm) as (b0, sa, se):
            quant, observed, natural_ids = replay0(b0, rotary, common, data0)
            # A captured FFN output includes its upstream input. Check both directions
            # with the FFN evaluated again, not merely transplanted.
            q_on_b, _, q_on_b_ids = moe(b0, common, gold[0])
            b_on_q, _, b_on_q_ids = moe(bf, embed, quant[0].bfloat16())
            require(sa.names == list(ATTN) and se.names == [n for pair in (natural_ids, q_on_b_ids)
                    for n, _ in checkpoint_calls([pair]) if n not in ATTN], 'block-0 packet selection mismatch')
        cells = block0_grid(common, gold, quant)
        cells.update(native_bf_hidden=bf_hidden, q_moe_on_bf_attention=(common+gold[0])+q_on_b,
                     bf_moe_on_q_attention=(common+quant[0])+b_on_q.float())
        require(torch.equal(cells['quantized'], observed), 'FP32 baseline construction drift')
        rounded = block0_grid(embed, tuple(t.bfloat16() for t in gold), tuple(t.bfloat16() for t in quant))
        require(torch.equal(rounded['both'].float(), bf_hidden), 'BF16 baseline construction drift')
        with packet_block(cfg, layout, args.packs/'1', pins[1], args.lib, arm) as (b1, sa, se):
            scores = {k: endpoint(b1, rotary, x, data1, natural=k=='quantized') for k, x in cells.items()}
            rounding = {k: endpoint(b1, rotary, x.float(), data1, natural=False) for k, x in rounded.items()}
            require(sa.names == list(ATTN)*(len(cells)+len(rounded)) and not se.names and
                    not any(se.session.opens), 'unexpected block-1 expert evaluation')
        for key, old in [('quantized', 'quantized'), ('native_bf_hidden', 'recompute_attention_on_bf_input')]:
            ref = prior['cells'][arm][old]
            require(scores[key]['logits'] == ref['logits'] and scores[key]['top2'] == ref['top2'],
                    'previous endpoint mismatch')
        results[arm] = dict(cells=scores, rounded_block0=rounding, block0_ids=dict(
            bf=gold_ids, quant=natural_ids, q_moe_on_bf_attention=q_on_b_ids, bf_moe_on_q_attention=b_on_q_ids))
        for k, v in dict(attention=quant[0], experts=quant[1], q_on_b=q_on_b, b_on_q=b_on_q).items():
            vectors[arm+'_'+k] = host(v.flatten())
    args.out.mkdir(mode=0o700)
    np.savez(args.out/'terms.npz', **vectors)
    dump(args.out/'result.json', dict(gpu=GPU, torch=torch.__version__, token_id=28723, position=POS,
         case=1, previous=PRIOR, reports=REPORTS, pins=PINS, cells=results, source=FIRST_SHA,
         script_sha256=sha256_file(Path(__file__)), terms_sha256=sha256_file(args.out/'terms.npz')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ('lib', 'meta', 'first', 'base-package', 'packs', 'panel', 'evidence', 'prior', 'out'):
        parser.add_argument('--'+n, required=True, type=Path)
    with wsl.gpu_lock(GPU):
        run(parser.parse_args())
