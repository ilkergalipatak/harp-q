"""Offline, one-token Mixtral layer-1 route x expert-weight ablation (quality only)."""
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

from audit_mixtral_phase import tensor_shapes
from audit_mixtral_vo import checked
from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import BASE, SHARED, checkpoint_calls, expert_names
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mixtral_depth import layer_keys, new_panel
from harpq.mixtral_token29 import combine, factorial
from mistral_mixed_inputs import device_settings
from mixtral_vo_worker import bind
from prepare_mixtral_block import dump, geometry, require
from prepare_mixtral_depth import sources
from run_mixtral_block import dense_package, set_weight

GPU = 'GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
PINS = 'c50a9af302c6fa9b711994d0b84431b67f1275d8dbf2fe92e07144a04c39e010'
REPORTS = {
    'bf16': 'bcaea40b20574122a4ccfe4298ebeb4b377dd9484911b502411a881e0998fa31',
    'trace33': '54b3eb497725688a06865fc180e241bb0aeb99334739704fc6c2a461725ce25b',
    'trace32': '3ea0cd60a4a077e5a816657d71ab3cdcfaa2ad3cde075043512aecd860a22728',
}
POS = 6 + 29 - 1


def archived(root, arm):
    report = json.loads(bound_bytes(root/arm/'report.json', REPORTS[arm], 65536))
    prev, row = report['data'][5:7]
    require((prev['case'], prev['layer'], row['case'], row['layer']) == (1, 0, 1, 1) and
            row['input'] == prev['hashes']['hidden'] and report['pins'] == PINS and
            report['gpu'] == GPU, 'unbound block-1 input')
    return (checked(root/arm/'1-0.npz', prev, tensor_shapes(62))['hidden'][POS],
            checked(root/arm/'1-1.npz', row, tensor_shapes(62)))


def replay(block, rotary, src, data, bf):
    dtype = torch.bfloat16 if bf else torch.float32
    def gpu(x):
        return torch.from_numpy(x).to(device='cuda', dtype=dtype).contiguous()
    cache = DynamicCache()
    cache.update(gpu(data['key'][:, :, :POS]), gpu(data['value'][:, :, :POS]), 0)
    x = gpu(src).reshape(1, 1, -1)
    pos = torch.tensor([POS], device='cuda')
    saved = {}
    def freeze(_module, args, output):
        saved.update(residual=args[0].flatten().clone(), moe_input=output.reshape(1, -1).clone())
    hook = block.post_attention_layernorm.register_forward_hook(freeze)
    try:
        y, logits = block(x, attention_mask=x.new_zeros(1, 1, 1, POS+1), position_ids=pos[None],
                          position_embeddings=rotary(x, pos[None]), past_key_value=cache,
                          cache_position=pos, use_cache=True, output_router_logits=True)
    finally:
        hook.remove()
    weights, ids = logits.flatten().softmax(0, dtype=torch.float32).topk(2)
    ids = ids.tolist()
    require(ids == data['top2'][POS].tolist() == ([2, 0] if bf else [3, 0]), 'route replay drift')
    differences = {}
    for name, actual, original in [('hidden', y.flatten(), data['hidden'][POS]),
                                   ('router', logits.flatten(), data['router'][POS]),
                                   ('key', cache.key_cache[0], data['key'][:, :, :POS+1]),
                                   ('value', cache.value_cache[0], data['value'][:, :, :POS+1])]:
        ref = gpu(original)
        torch.testing.assert_close(actual, ref, atol=.002, rtol=.002)
        differences[name] = (actual.float()-ref.float()).abs().max().item()
    return dict(**saved, ids=ids, rank=weights/weights.sum(), logits=logits.flatten().float(),
                original=gpu(data['hidden'][POS]).float(), diffs=differences, block_input=x.flatten())


def array(x):
    return x.flatten().float().cpu().numpy()


def counterfactuals(arm, frozen, gold, w4, bf, out):
    r, x = frozen['residual'].float(), frozen['moe_input'].float()
    natural, oracle = [3, 0], gold['ids']
    # On the extra clean-input control, [3,0] is forced, not a natural BF16 decision.
    rank = frozen['rank']
    regather = frozen['logits'][oracle].softmax(0)
    expert = {tag: {i: block.block_sparse_moe.experts[i](x).flatten() for i in (0, 2, 3)}
              for tag, block in [('w4', w4), ('bf16', bf)]}
    vectors = {f'{tag}_{i}': array(v) for tag, rows in expert.items() for i, v in rows.items()}
    vectors.update(residual=array(r), moe_input=array(x), block_input=array(frozen['block_input']),
                   reference=array(gold['original']), observed=array(frozen['original']))
    def cell(name, ids, weights, tag):
        mixture = torch.zeros_like(r)
        for i, w in sorted(zip(ids, weights), key=lambda item: item[0]):
            mixture.add_(expert[tag][i] * w)
        v = array(r + mixture)
        check = combine(array(r), {i: vectors[f'{tag}_{i}'] for i in ids}, ids, array(weights))
        np.testing.assert_array_equal(v, check)
        vectors[name] = v
        return v
    cells = {key: cell(key, ids, rank, tag) for key, ids, tag in
             [('baseline', natural, 'w4'), ('ids', oracle, 'w4'),
              ('weights', natural, 'bf16'), ('both', oracle, 'bf16')]}
    if arm != 'bf16':
        np.testing.assert_allclose(cells['baseline'], vectors['observed'], atol=.002, rtol=.002)
    else:
        # FP32 expert arithmetic on BF16-source weights vs genuine BF16 arithmetic.
        require(factorial(vectors['reference'], cells)['rel_l2']['both'] < .02, 'BF16 control drift')
    sensitivity = {}
    for label, coeff in [('regather', regather), ('gold_rank', gold['rank'])]:
        alt = dict(cells)
        for key, tag in [('ids', 'w4'), ('both', 'bf16')]:
            alt[key] = cell(label+'_'+key, oracle, coeff, tag)
        sensitivity[label] = dict(weights=array(coeff).tolist(), rel_l2=factorial(vectors['reference'], alt)['rel_l2'])
    np.savez(out/(arm+'.npz'), **vectors)
    return dict(**factorial(vectors['reference'], cells), observed_ids=frozen['ids'],
                rank=array(rank).tolist(), sensitivity=sensitivity, replay_max_abs=frozen['diffs'],
                norms={k: float(np.linalg.norm(v.astype('f8'))) for k, v in vectors.items()},
                vectors_sha256=sha256_file(out/(arm+'.npz')))


@torch.inference_mode()
def run(a):
    wsl.check_idle(GPU)
    wsl.verify_cuda_mask(GPU)
    device_settings()
    require(torch.__version__ == '2.7.1+cu126' and torch.cuda.device_count() == 1 and
            sha256_file(a.lib) == wsl.TRACE_SHA, 'runtime identity')
    ids = new_panel(a.panel)
    pins = json.loads(bound_bytes(a.packs/'pins.json', PINS, 65536))[1]
    package = a.packs/'1'
    receipt = json.loads(bound_bytes(package/'receipt.json', pins['receipt'], 65536))
    require(sha256_file(package/'shared.safetensors') == receipt['shared'], 'changed shared weights')
    catalog = json.loads(bound_bytes(package/'experts/expert-set.json', receipt['catalog'], 65536))['experts']
    shared = load_file(package/'shared.safetensors')
    a.out.mkdir(mode=0o700)
    with ExitStack() as stack:
        index, files = sources(a.meta, a.first, a.second, stack)
        cfgdict = json.loads((a.meta/'config.json').read_bytes())
        layout, keys = geometry(cfgdict), layer_keys(index, 1)
        require(receipt['layer'] == 1 and keys == receipt['source_keys'], 'wrong decoder block')
        cfg = MixtralConfig.from_dict(cfgdict)
        cfg._attn_implementation = 'eager'
        rotary = MixtralRotaryEmbedding(cfg, device='cuda')
        def empty():
            with torch.device('meta'):
                return MixtralDecoderLayer(cfg, layer_idx=0).eval()
        bf = empty()
        for n in layout:
            key = keys[n+'.weight']
            w = files[index[key]].get_tensor(key)
            require(w.dtype == torch.bfloat16 and tuple(w.shape) == layout[n], 'wrong BF16 weight')
            if n in SHARED:
                require(torch.equal(w.float(), shared[n+'.weight']), 'gate or norm source mismatch')
            bf.get_submodule(n.removeprefix(BASE)).weight = torch.nn.Parameter(w.cuda(), requires_grad=False)
        frozen = {'bf16': replay(bf, rotary, *archived(a.evidence, 'bf16'), True)}
        for arm in ('trace33', 'trace32'):
            block = empty()
            for n in SHARED:
                set_weight(block, n, shared[n+'.weight'], layout)
            with ExitStack() as sessions:
                sa, se = bind(block, layout, receipt, SimpleNamespace(package=package, library=a.lib),
                              sessions, int(arm[-1]), receipt_pin=pins['receipt'], table_pin=pins['table'])
                block.eval()
                frozen[arm] = replay(block, rotary, *archived(a.evidence, arm), False)
                require(sa.names + se.names == [n for n, _ in checkpoint_calls([frozen[arm]['ids']])],
                        'native projections do not match selected IDs')
        w4 = empty()
        for i in (0, 2, 3):
            folder = package/'experts'/f'expert-{i}'
            bound_bytes(folder/'manifest.json', catalog[i]['manifest_sha256'], 65536)
            dense_package(w4, folder, expert_names(i), 2, layout, native_checksum(a.lib))
            bf.block_sparse_moe.experts[i].float()
        result = {arm: counterfactuals(arm, f, frozen['bf16'], w4, bf, a.out) for arm, f in frozen.items()}
    dump(a.out/'result.json', dict(gpu=GPU, torch=torch.__version__, case=1, position=POS,
         token_id=int(ids[1, POS]), reports=REPORTS, pins=PINS, script_sha256=sha256_file(Path(__file__)),
         data=result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('lib', 'meta', 'first', 'second', 'packs', 'panel', 'evidence', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    with wsl.gpu_lock(GPU):
        run(p.parse_args())
