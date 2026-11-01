#!/usr/bin/env python3
"""P0 quality control ONLY: decoded dense FP16, never a compressed/offload benchmark.

See docs/SPEC_REAL_MODEL_PILOT.md. Outputs must be new paths outside tracked source.
Optional dependencies are pinned in requirements/pilot-linux.lock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from harpq.chunk_container import write_chunked_container
from harpq.integrity import sha256_file
from harpq.model_pilot import load_prefix, quality_summary, rtn4, storage_bytes, token_windows
from harpq.quantization import quantize_progressive

MODEL_ID = 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T'
MODEL_REVISION = '59f6f375b26bde864a6ca194a9a3044570490064'
DATA_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
PROJECTIONS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def source_commit():
    root = Path(__file__).resolve().parents[1]
    status = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain']).decode()
    if status.strip():
        raise RuntimeError('pilot evidence requires a clean source checkout')
    return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD']).decode().strip()


def load_model(assets):
    model = AutoModelForCausalLM.from_pretrained(
        assets / 'model', torch_dtype=torch.float16, local_files_only=True,
        trust_remote_code=False, use_safetensors=True, attn_implementation='eager').eval()
    if model.config.model_type != 'llama' or model.config.num_hidden_layers != 22:
        raise ValueError('P0 contract is restricted to the frozen TinyLlama architecture')
    return model


def projection_layers(model):
    layers = {name: module for name, module in model.named_modules()
              if name.startswith('model.layers.') and isinstance(module, torch.nn.Linear)
              and name.rsplit('.', 1)[-1] in PROJECTIONS}
    if len(layers) != 7 * model.config.num_hidden_layers:
        raise ValueError('unexpected projection coverage')
    if any(layer.bias is not None for layer in layers.values()):
        raise ValueError('unexpected projection bias')
    return layers


def prepare(assets, output):
    commit = source_commit()
    output.mkdir()  # No overwrite/resume that could mix different artifacts.
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(assets / 'model', local_files_only=True,
                                               trust_remote_code=False)
    hashes = {str(p.relative_to(assets)): sha256_file(p)
              for p in sorted((assets / 'model').iterdir()) if p.is_file()}
    data = {}
    for split in ('test', 'validation'):
        path = assets / 'data' / 'wikitext-2-raw-v1' / f'{split}-00000-of-00001.parquet'
        hashes[str(path.relative_to(assets))] = sha256_file(path)
        text = '\n\n'.join(pq.read_table(path, columns=['text'])['text'].to_pylist())
        data[split] = tokenizer(text, add_special_tokens=False)['input_ids']
    windows = token_windows(data['test'], 512, 8)
    prompt = np.asarray(data['validation'][:128], dtype=np.int64)
    if prompt.shape != (128,):
        raise ValueError('validation prompt too short')
    np.savez(output / 'tokens.npz', windows=windows, prompt=prompt)
    model = load_model(assets)
    layers = projection_layers(model)
    total_parameters = sum(p.numel() for p in model.parameters())
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    quantized_parameters = sum(m.weight.numel() for m in layers.values())
    entries = []
    start = time.perf_counter()
    for index, (name, layer) in enumerate(layers.items()):
        matrix = quantize_progressive(layer.weight.detach().float().numpy())
        folder = f'matrix-{index:03d}'
        write_chunked_container(output / folder, {name: matrix})
        entries.append(dict(name=name, folder=folder, shape=list(matrix.original_shape),
                            code_scale_bytes=[sum(s.payload_bytes for s in matrix.stages[:p])
                                              for p in range(1, 5)],
                            storage=[storage_bytes(output / folder, p) for p in range(1, 5)]))
        print(json.dumps(dict(prepared=index + 1, total=len(layers), name=name,
                              elapsed_seconds=time.perf_counter()-start)), flush=True)
    write_json(output / 'inventory.json', dict(
        schema='harpq-model-pilot-v1', source_commit=commit, model_id=MODEL_ID,
        model_revision=MODEL_REVISION, dataset_id='Salesforce/wikitext',
        dataset_revision=DATA_REVISION, asset_sha256=hashes,
        tokens_sha256=sha256_file(output / 'tokens.npz'),
        window_ids_sha256=hashlib.sha256(windows.astype('<i8').tobytes()).hexdigest(),
        total_parameters=total_parameters, quantized_parameters=quantized_parameters,
        total_fp16_parameter_bytes=total_bytes,
        unquantized_parameter_bytes=total_bytes - quantized_parameters * 2,
        matrices=entries, preparation_seconds=time.perf_counter()-start))


@torch.inference_mode()
def measure_quality(model, windows):
    totals = []
    for window in windows:
        ids = torch.tensor(window[None], dtype=torch.long, device='cuda')
        logits = model(ids, use_cache=False).logits[0].float()
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite model logits')
        loss = torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:], reduction='sum')
        totals.append((float(loss.item()), len(window) - 1))
    return dict(**quality_summary(totals), window_nll_sum_count=totals)


@torch.inference_mode()
def generate_timed(model, prompt, output_tokens=32):
    past = None
    current = prompt
    times, emitted = [], []
    for _ in range(output_tokens):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = model(current, past_key_values=past, use_cache=True)
        current = result.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
        if not torch.isfinite(result.logits).all():
            raise ValueError('nonfinite generation logits')
        past = result.past_key_values
        emitted.append(int(current.item()))
    return dict(ttft_ms=times[0], itl_ms=times[1:], output_token_ids=emitted,
                total_forward_argmax_ms=sum(times))


def memory_peaks():
    return dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved())


def measure(assets, prepared, output, condition):
    commit = source_commit()
    if not torch.cuda.is_available():
        raise RuntimeError('this pilot requires CUDA; CPU/MPS fallback is forbidden')
    output.mkdir()
    inventory = json.loads((prepared / 'inventory.json').read_text())
    for path, digest in inventory['asset_sha256'].items():
        if sha256_file(assets / path) != digest:
            raise ValueError(f'asset hash mismatch: {path}')
    if sha256_file(prepared / 'tokens.npz') != inventory['tokens_sha256']:
        raise ValueError('token artifact hash mismatch')
    torch.manual_seed(20261101)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    model = load_model(assets)
    layers = projection_layers(model)
    if list(layers) != [entry['name'] for entry in inventory['matrices']]:
        raise ValueError('inventory projection coverage mismatch')
    storage = dict(serialized_harpq_bytes=None, rtn_payload_estimate_bytes=None)
    if condition.startswith('p'):
        prefix = int(condition[1:])
        for entry in inventory['matrices']:
            decoded = load_prefix(prepared / entry['folder'], entry['name'], prefix)
            with torch.no_grad():
                layers[entry['name']].weight.copy_(torch.from_numpy(decoded))
        storage['serialized_harpq_bytes'] = inventory['unquantized_parameter_bytes'] + sum(
            entry['storage'][prefix - 1]['selected_total_bytes'] for entry in inventory['matrices'])
    elif condition == 'rtn4':
        total = inventory['unquantized_parameter_bytes']
        for layer in layers.values():
            decoded, size = rtn4(layer.weight.detach().float().numpy())
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(decoded))
            total += size
        storage['rtn_payload_estimate_bytes'] = total
    model.cuda()
    with np.load(prepared / 'tokens.npz', allow_pickle=False) as tokens:
        windows = tokens['windows'].copy()
        prompt = torch.tensor(tokens['prompt'][None], dtype=torch.long, device='cuda')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    quality = measure_quality(model, windows)
    quality_memory = memory_peaks()
    warmup = generate_timed(model, prompt)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trials = [generate_timed(model, prompt) for _ in range(3)]
    if any(t['output_token_ids'] != warmup['output_token_ids'] for t in trials):
        raise ValueError('nondeterministic repeated generation')
    latency_memory = memory_peaks()
    itl = [v for t in trials for v in t['itl_ms']]
    result = dict(
        schema='harpq-model-pilot-result-v1', condition=condition, source_commit=commit,
        inventory_sha256=sha256_file(prepared / 'inventory.json'),
        execution_backend='torch_dense_fp16' if condition == 'fp16' else 'torch_dense_reconstruction',
        native_harpq_execution=False, ssd_bytes_per_token=None, h2d_bytes_per_token=None,
        model_revision=MODEL_REVISION, dataset_revision=DATA_REVISION,
        tokens_sha256=inventory['tokens_sha256'], quality=quality, storage=storage,
        runtime_model_parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
        quality_cuda_peak=quality_memory, latency_cuda_peak=latency_memory,
        process_rss_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        settings=dict(seed=20261101, batch=1, dtype='float16', attention='eager', tf32=False,
                      timing_scope='synchronized_forward_argmax_excludes_validation_and_loading',
                      cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                      windows=8, targets_per_window=512, prompt_tokens=128, output_tokens=32,
                      warmup_requests=1, measured_requests=3, eos_termination=False),
        latency=dict(ttft_median_ms=float(np.median([t['ttft_ms'] for t in trials])),
                     itl_median_ms=float(np.median(itl)), itl_p95_ms=float(np.percentile(itl, 95)),
                     warmup=warmup, trials=trials),
        torch_version=torch.__version__, torch_cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        nvidia_smi=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                           '--format=csv,noheader']).decode().strip())
    write_json(output / 'result.json', result)
    print(json.dumps(dict(condition=condition, quality=quality, storage=storage,
                         latency={k: v for k, v in result['latency'].items()
                                  if k not in ('warmup', 'trials')})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'measure'])
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--condition', choices=['fp16', 'p1', 'p2', 'p3', 'p4', 'rtn4'])
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.assets, args.output)
    elif args.prepared is None or args.condition is None:
        parser.error('measure requires --prepared and --condition')
    else:
        measure(args.assets, args.prepared, args.output, args.condition)


if __name__ == '__main__':
    main()
