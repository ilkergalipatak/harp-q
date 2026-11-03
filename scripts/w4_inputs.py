"""B1 asset checks and train-only teacher statistics; no downloads or held-out scoring."""
import argparse
import json
from pathlib import Path

from run_model_pilot import (MODEL_REVISION, DATA_REVISION, load_model, projection_layers,
                             source_commit, write_json)
import numpy as np
import torch

from harpq.integrity import sha256_file
from harpq.w4_protocol import SEEDS, GPTQ_SETTINGS, token_hash, diagnostic_rows


def runtime():
    if not torch.cuda.is_available():
        raise RuntimeError('NVIDIA CUDA required; CPU/MPS fallback forbidden')
    torch.manual_seed(20261101)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def read_protocol(protocol, old, c1):
    info = json.loads((protocol/'protocol.json').read_text())
    p0 = json.loads((old/'prepared'/'inventory.json').read_text())
    previous = json.loads((c1/'collection'/'collection.json').read_text())
    if (info['schema'] != 'harpq-w4-protocol-v1' or info['model_revision'] != MODEL_REVISION
            or info['dataset_revision'] != DATA_REVISION or info['calibration_seeds'] != list(SEEDS)
            or info['gptq_settings'] != GPTQ_SETTINGS):
        raise ValueError('B1 protocol configuration mismatch')
    assets = old/'assets'
    for name, digest in p0['asset_sha256'].items():
        if sha256_file(assets/name) != digest:
            raise ValueError(f'original asset mismatch: {name}')
    expected_model = {name.removeprefix('model/'): digest
                      for name, digest in p0['asset_sha256'].items() if name.startswith('model/')}
    if info['model_asset_sha256'] != expected_model or info['split_sha256'] != previous['split_sha256']:
        raise ValueError('protocol assets differ from P0/C1')
    if sha256_file(protocol/'tokens.npz') != info['tokens_sha256']:
        raise ValueError('B1 token archive hash mismatch')
    with np.load(protocol/'tokens.npz', allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    expected = {f'calibration_{seed}': (128, 512) for seed in SEEDS}
    expected.update(validation=(64, 513), test=(64, 513))
    if set(arrays) != set(expected):
        raise ValueError('B1 token split coverage mismatch')
    for name, shape in expected.items():
        if (arrays[name].shape != shape or arrays[name].dtype.kind not in 'iu'
                or token_hash(arrays[name]) != info['selection']['token_sha256'][name]):
            raise ValueError(f'B1 token IDs/shape mismatch: {name}')
    return info, arrays


@torch.no_grad()
def collect_teacher(model, windows):
    layers = projection_layers(model)
    selected = diagnostic_rows(windows.size)
    result = {name: dict(sum2=np.zeros(m.in_features, np.float64), count=0, rows=[])
              for name, m in layers.items()}
    def capture(name):
        def hook(module, args):
            x = args[0].detach().float().reshape(-1, module.in_features).cpu().numpy()
            if not np.isfinite(x).all():
                raise ValueError('nonfinite teacher inputs')
            state = result[name]
            start, end = state['count'], state['count']+len(x)
            indices = selected[(selected >= start) & (selected < end)]-start
            if len(indices):
                state['rows'].append(x[indices].copy())
            state['sum2'] += np.sum(x.astype(np.float64)**2, axis=0)
            state['count'] = end
        return hook
    handles = []
    try:
        for name, module in layers.items():
            handles.append(module.register_forward_pre_hook(capture(name)))
        for index, ids in enumerate(windows):
            model(torch.tensor(ids[None], dtype=torch.long, device='cuda'), use_cache=False)
            if (index+1) % 16 == 0:
                print(json.dumps(dict(teacher_windows=index+1, total=len(windows))), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    final = {}
    for name, state in result.items():
        if state['count'] != windows.size:
            raise ValueError('incomplete teacher activation coverage')
        samples = np.concatenate(state['rows'])
        if len(samples) != len(selected):
            raise ValueError('teacher diagnostic sample count mismatch')
        final[name] = dict(m2=state['sum2']/state['count'], count=state['count'], samples=samples)
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'old', 'c1', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--seed', type=int, choices=SEEDS, required=True)
    a = p.parse_args()
    commit = source_commit()
    info, arrays = read_protocol(a.protocol, a.old, a.c1)
    runtime()
    a.output.mkdir()
    windows = arrays[f'calibration_{a.seed}']
    np.savez(a.output/'tokens.npz', calibration=windows,
             validation=arrays['validation'], fresh_test=arrays['test'])
    model = load_model(a.old/'assets').cuda()
    stats = collect_teacher(model, windows)
    entries = []
    for index, (name, value) in enumerate(stats.items()):
        filename = f'input-{index:03d}.npz'
        np.savez(a.output/filename, m2=value['m2'], samples=value['samples'])
        entries.append(dict(name=name, file=filename, sha256=sha256_file(a.output/filename),
                            observed_tokens=value['count'], sampled_tokens=len(value['samples'])))
    write_json(a.output/'collection.json', dict(source_commit=commit, seed=a.seed,
        protocol_sha256=sha256_file(a.protocol/'protocol.json'), dataset_revision=DATA_REVISION,
        split_sha256=info['split_sha256'], tokens_sha256=sha256_file(a.output/'tokens.npz'),
        calibration_ids_sha256=token_hash(windows), entries=entries,
        model_asset_sha256=info['model_asset_sha256']))
    print(f'Train-only collection complete: seed{a.seed}, {windows.size} tokens, {len(entries)} matrices')


if __name__ == '__main__':
    main()
