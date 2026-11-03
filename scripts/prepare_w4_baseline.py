"""Prepare original GPTQ or grid-matched RTN dense replay weights using train-only B1 tokens."""
import argparse
import json
from pathlib import Path
import time

from run_model_pilot import load_model, projection_layers, source_commit, write_json
import torch
from safetensors.torch import load_file, save_file

from harpq.integrity import sha256_file
from harpq.w4_protocol import SEEDS, GPTQ_SETTINGS, token_hash
from w4_adapter import load_upstream, grid_rtn, capture_inputs, replay_block, quantize_block
from w4_inputs import runtime, read_protocol


def save_dense(model, folder, metadata):
    folder.mkdir()
    matrices = []
    for index, (name, layer) in enumerate(projection_layers(model).items()):
        weights = layer.weight.detach().cpu().contiguous()
        if weights.dtype != torch.float16 or not torch.isfinite(weights).all():
            raise ValueError('dense artifact must be finite FP16')
        filename = f'matrix-{index:03d}.safetensors'
        save_file({'weight': weights}, folder/filename)
        matrices.append(dict(name=name, shape=list(weights.shape), file=filename,
                             sha256=sha256_file(folder/filename), bytes=(folder/filename).stat().st_size))
    info = dict(metadata, schema='harpq-w4-dense-v1', matrices=matrices,
        artifact_encoding='dense_fp16_replay_not_compressed', physical_w4_bytes=None,
        runtime_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
    write_json(folder/'inventory.json', info)
    return info


@torch.no_grad()
def install_dense(model, folder):
    info = json.loads((folder/'inventory.json').read_text())
    layers = projection_layers(model)
    if (info['schema'] != 'harpq-w4-dense-v1' or
            [entry['name'] for entry in info['matrices']] != list(layers)):
        raise ValueError('dense artifact coverage/schema mismatch')
    for index, entry in enumerate(info['matrices']):
        if entry['file'] != f'matrix-{index:03d}.safetensors':
            raise ValueError('unexpected dense artifact path')
        path = folder/entry['file']
        if sha256_file(path) != entry['sha256']:
            raise ValueError('dense artifact hash mismatch')
        saved = load_file(path, device='cpu')
        if set(saved) != {'weight'}:
            raise ValueError('unexpected dense artifact tensor')
        weights = saved['weight']
        layer = layers[entry['name']]
        if (list(weights.shape) != entry['shape'] or weights.shape != layer.weight.shape
                or weights.dtype != torch.float16 or not torch.isfinite(weights).all()):
            raise ValueError('dense artifact shape/dtype/value mismatch')
        layer.weight.copy_(weights)
    return info


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'old', 'c1', 'upstream', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--method', choices=['gptq4', 'grid_rtn4'], required=True)
    p.add_argument('--seed', type=int, choices=SEEDS)
    a = p.parse_args()
    if (a.method == 'gptq4') != (a.seed is not None):
        p.error('exactly GPTQ requires a calibration seed')
    if a.output.exists():
        raise FileExistsError(a.output)
    commit = source_commit()
    info, arrays = read_protocol(a.protocol, a.old, a.c1)
    runtime()
    core, provenance = load_upstream(a.upstream)
    model = load_model(a.old/'assets').cuda()
    start = time.perf_counter()
    coverage = {}
    calibration_hash = None
    parity_max_abs = None
    if a.method == 'grid_rtn4':
        for index, (name, layer) in enumerate(projection_layers(model).items()):
            layer.weight.copy_(grid_rtn(layer.weight, core))
            print(json.dumps(dict(grid_done=index+1, name=name)), flush=True)
    else:
        windows = arrays[f'calibration_{a.seed}']
        calibration_hash = token_hash(windows)
        inputs = capture_inputs(model, windows)
        # Real architecture/context parity before any fitting, using TRAIN only.
        hidden, kwargs = inputs[0]
        for block in model.model.layers:
            hidden = replay_block(block, hidden, kwargs)
        replay = model.lm_head(model.model.norm(hidden))
        direct = model(torch.tensor(windows[:1], device='cuda'), use_cache=False).logits
        torch.testing.assert_close(replay, direct, atol=0, rtol=0)
        parity_max_abs = float((replay-direct).abs().max())
        del replay, direct, hidden
        for index, block in enumerate(model.model.layers):
            counts = quantize_block(block, inputs, core)
            coverage.update({f'model.layers.{index}.{name}': count for name, count in counts.items()})
            inputs = [(replay_block(block, hidden, kwargs).cpu(), kwargs) for hidden, kwargs in inputs]
            print(json.dumps(dict(gptq_block=index+1, total=len(model.model.layers),
                                  seed=a.seed, elapsed=time.perf_counter()-start)), flush=True)
        if set(coverage) != set(projection_layers(model)) or set(coverage.values()) != {65536}:
            raise ValueError('full-model GPTQ calibration coverage mismatch')
        del inputs
    save_dense(model, a.output, dict(source_commit=commit, condition=a.method, seed=a.seed,
        protocol_sha256=sha256_file(a.protocol/'protocol.json'), upstream=provenance,
        calibration_ids_sha256=calibration_hash, calibration_coverage=coverage,
        model_revision=info['model_revision'], dataset_revision=info['dataset_revision'],
        settings=GPTQ_SETTINGS if a.method == 'gptq4' else
            dict(bits=4, groupsize=128, perchannel=True, sym=False, mse=False),
        grid_calculation_dtype='float32', weight_dtype='float16', true_sequential=a.method == 'gptq4',
        unquantized_replay_max_abs=parity_max_abs, preparation_seconds=time.perf_counter()-start,
        torch_version=torch.__version__, torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)))
    print('Complete: dense replay artifacts only; no held-out scoring or compressed-memory claim', flush=True)


if __name__ == '__main__':
    main()
