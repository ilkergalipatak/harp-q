"""Frozen validation/fresh-test comparison; all execution is dense FP16 reconstruction."""
import argparse
import json
from pathlib import Path
import resource
import subprocess

import numpy as np
import torch
from harpq.integrity import sha256_file
from harpq.model_pilot import load_prefix, rtn4
from prepare_calibration import verify_collection
from run_model_pilot import (
    generate_timed, load_model, measure_quality, memory_peaks, projection_layers, source_commit,
    write_json,
)


def install_prefix(model, prepared, prefix, category=None):
    """Copy verified v2 reconstructions into the exact existing projection inventory."""
    if category not in (None,'self_attn','mlp'):
        raise ValueError('unknown projection category')
    info = json.loads((prepared/'inventory.json').read_text())
    layers = projection_layers(model)
    names = [e['name'] for e in info['matrices']]
    if len(names) != len(set(names)) or set(names) != set(layers):
        raise ValueError('projection coverage mismatch')
    for entry in info['matrices']:
        name,folder = entry['name'],entry['folder']
        if not isinstance(folder,str) or Path(folder).name != folder or not folder.startswith('matrix-'):
            raise ValueError('invalid matrix directory')
        if category is not None and f'.{category}.' not in name:
            continue
        decoded = load_prefix(prepared/folder,name,prefix)
        if decoded.shape != tuple(layers[name].weight.shape):
            raise ValueError('matrix shape mismatch')
        with torch.no_grad():
            layers[name].weight.copy_(torch.from_numpy(decoded))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--old',required=True,type=Path)
    p.add_argument('--condition',required=True,choices=['fp16','legacy2','rtn4','joint2',
        'diag1','diag2','diag3','diag4','attention2','mlp2'])
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    commit = source_commit()
    if not torch.cuda.is_available():
        raise RuntimeError('NVIDIA CUDA required')
    collection = a.root/'collection'
    verify_collection(a.old/'assets',collection)
    a.output.mkdir()
    torch.manual_seed(20261101)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    model = load_model(a.old/'assets')
    c = a.condition
    inventory = None
    storage = None
    category = {'attention2':'self_attn','mlp2':'mlp'}.get(c)
    if c == 'rtn4':
        for layer in projection_layers(model).values():
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(rtn4(layer.weight.float().numpy())[0]))
    elif c != 'fp16':
        prepared = a.old/'prepared' if c in ('legacy2','attention2','mlp2') else (
            a.root/('joint' if c=='joint2' else 'diagonal'))
        inventory = sha256_file(prepared/'inventory.json')
        info = json.loads((prepared/'inventory.json').read_text())
        if c.startswith(('joint','diag')) and info['collection_sha256'] != sha256_file(collection/'collection.json'):
            raise ValueError('candidate belongs to another calibration run')
        install_prefix(model,prepared,int(c[-1]),category)
        if category is None:
            storage = info['unquantized_parameter_bytes'] + sum(
                e['storage'][int(c[-1])-1]['selected_total_bytes'] for e in info['matrices'])
    model.cuda()
    with np.load(collection/'tokens.npz',allow_pickle=False) as data:
        windows = {s:data[s].copy() for s in ('validation','fresh_test')}
    if category is not None:
        windows = {'validation':windows['validation']}
    torch.cuda.reset_peak_memory_stats()
    quality = {split:measure_quality(model,ids) for split,ids in windows.items()}
    quality_peak = memory_peaks()
    latency = None
    if category is None:
        prompt = torch.tensor(windows['validation'][:1,:128],dtype=torch.long,device='cuda')
        warm = generate_timed(model,prompt)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        trials = [generate_timed(model,prompt) for _ in range(3)]
        if any(t['output_token_ids'] != warm['output_token_ids'] for t in trials):
            raise ValueError('nondeterministic repeated generation')
        itl = [v for t in trials for v in t['itl_ms']]
        latency = dict(warmup=warm,trials=trials,ttft_median_ms=float(np.median([t['ttft_ms'] for t in trials])),
            itl_median_ms=float(np.median(itl)),itl_p95_ms=float(np.percentile(itl,95)),
            cuda_peak=memory_peaks())
    result = dict(schema='harpq-calibration-eval-v1',condition=c,source_commit=commit,
        collection_sha256=sha256_file(collection/'collection.json'),
        tokens_sha256=sha256_file(collection/'tokens.npz'),inventory_sha256=inventory,
        quality=quality,latency=latency,quality_cuda_peak=quality_peak,
        execution_backend='torch_dense_fp16' if c=='fp16' else 'torch_dense_reconstruction',
        native_harpq_execution=False,ssd_bytes_per_token=None,h2d_bytes_per_token=None,
        serialized_packs_metadata_plus_remaining_tensor_bytes=storage,
        model_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
        process_rss_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        settings=dict(seed=20261101,attention='eager',dtype='float16',tf32=False,batch=1,
            targets_per_split=4096,prompt_tokens=128,output_tokens=32,warmup_requests=1,
            measured_requests=3,timing_scope='synchronized_forward_argmax'),
        torch_version=torch.__version__,torch_cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),nvidia_smi=subprocess.check_output(['nvidia-smi',
            '--query-gpu=name,driver_version,memory.total','--format=csv,noheader']).decode().strip())
    write_json(a.output/'result.json',result)
    print(json.dumps(dict(condition=c,ppl={s:q['perplexity'] for s,q in quality.items()})),flush=True)


if __name__=='__main__':
    main()
