"""One fresh-process B1 condition. Dense FP16 quality/diagnostic timing, never native offload."""
import argparse
import json
from pathlib import Path
import resource
import subprocess

from run_model_pilot import (load_model, projection_layers, measure_quality, generate_timed,
                             memory_peaks, source_commit, write_json)
import numpy as np
import torch

from harpq.integrity import sha256_file
from harpq.model_pilot import rtn4
from harpq.w4_artifacts import artifact_plan, validate_plan, verify_files
from harpq.w4_evidence import SETTINGS
from harpq.w4_protocol import conditions
from evaluate_calibration import install_prefix
from prepare_w4_baseline import install_dense
from w4_inputs import read_protocol, runtime


def check_catalog(catalog):
    validate_plan(catalog['plan'])
    required = {v['artifact'] for v in artifact_plan().values() if v['artifact']}
    if catalog['schema'] != 'harpq-w4-artifact-set-v1' or set(catalog['artifacts']) != required:
        raise ValueError('incomplete B1 artifact set')
    for item in catalog['artifacts'].values():
        snapshot = item['snapshot']
        if sha256_file(Path(snapshot['root'])/'inventory.json') != snapshot['files']['inventory.json']:
            raise ValueError('changed candidate completion marker')


@torch.no_grad()
def install_condition(model, condition, catalog):
    check_catalog(catalog)
    if condition not in conditions():
        raise ValueError('unknown B1 condition')
    binding = catalog['plan'][condition]
    key, prefix = binding['artifact'], binding['prefix']
    if key is not None:
        snapshot = catalog['artifacts'][key]['snapshot']
        verify_files(snapshot)
        folder = Path(snapshot['root'])
        if prefix is not None:
            install_prefix(model, folder, prefix)
        else:
            install_dense(model, folder)
        verify_files(snapshot)
    elif condition == 'rtn4':
        for layer in projection_layers(model).values():
            layer.weight.copy_(torch.from_numpy(rtn4(layer.weight.detach().float().cpu().numpy())[0]))


@torch.no_grad()
def quality_splits(model, windows):
    if set(windows) != {'validation', 'test'} or any(
            ids.shape != (64,513) or ids.dtype.kind not in 'iu' or np.any(ids < 0)
            for ids in windows.values()):
        raise ValueError('B1 requires two64x513 token arrays, not historical C1 windows')
    return {split:measure_quality(model, ids) for split,ids in windows.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--artifact-sha256', required=True)
    p.add_argument('--condition', choices=conditions(), required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    commit = source_commit()
    if sha256_file(a.artifacts) != a.artifact_sha256:
        raise ValueError('frozen artifact set hash mismatch')
    catalog = json.loads(a.artifacts.read_text())
    check_catalog(catalog)
    verify_files(catalog['evidence']['protocol'])
    protocol = Path(catalog['root'])/'protocol'
    info, arrays = read_protocol(protocol, Path(catalog['old']), Path(catalog['c1']))
    if (sha256_file(protocol/'protocol.json') != catalog['protocol_sha256']
            or info['tokens_sha256'] != catalog['tokens_sha256']):
        raise ValueError('frozen protocol mismatch')
    runtime()
    a.output.mkdir()
    model = load_model(Path(catalog['old'])/'assets')
    install_condition(model, a.condition, catalog)
    parameter_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
    if parameter_bytes != catalog['model_parameter_bytes']:
        raise ValueError('runtime model size differs from frozen FP16 control')
    model.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    quality = quality_splits(model, {s:arrays[s] for s in ('validation','test')})
    quality_peak = memory_peaks()
    prompt = torch.tensor(arrays['validation'][:1,:128], dtype=torch.long, device='cuda')
    warmup = generate_timed(model, prompt, output_tokens=32)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trials = [generate_timed(model, prompt, output_tokens=32) for _ in range(3)]
    if any(t['output_token_ids'] != warmup['output_token_ids'] for t in trials):
        raise ValueError('nondeterministic repeated generation')
    itl = [v for t in trials for v in t['itl_ms']]
    binding = catalog['plan'][a.condition]
    storage = None
    if binding['prefix'] is not None:
        storage = dict(catalog['artifacts'][binding['artifact']]['storage'][binding['prefix']-1])
        storage['plus_remaining_fp16_parameters_bytes'] = (
            storage['selected_total_bytes'] + catalog['unquantized_parameter_bytes'])
    check_catalog(catalog)
    if sha256_file(a.artifacts) != a.artifact_sha256:
        raise ValueError('artifact set changed during evaluation')
    result = dict(schema='harpq-w4-result-v1', condition=a.condition, source_commit=commit,
        protocol_sha256=catalog['protocol_sha256'], artifact_set_sha256=a.artifact_sha256,
        tokens_sha256=info['tokens_sha256'], model_revision=info['model_revision'],
        dataset_revision=info['dataset_revision'], quality=quality, settings=SETTINGS,
        quality_cuda_peak=quality_peak, model_parameter_bytes=parameter_bytes,
        execution_backend='torch_dense_fp16' if a.condition=='fp16' else 'torch_dense_reconstruction',
        native_harpq_execution=False, ssd_bytes_per_token=None, h2d_bytes_per_token=None,
        harpq_storage=storage, baseline_physical_w4_bytes=None,
        process_rss_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        latency=dict(warmup=warmup, trials=trials, cuda_peak=memory_peaks(),
            ttft_median_ms=float(np.median([t['ttft_ms'] for t in trials])),
            itl_median_ms=float(np.median(itl)), itl_p95_ms=float(np.percentile(itl,95))),
        latency_settings=dict(prompt_tokens=128, output_tokens=32, warmup_requests=1,
            measured_requests=3, eos_termination=False,
            timing_scope='synchronized_forward_argmax_excludes_loading_and_validation'),
        torch_version=torch.__version__, torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
        nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
                                          '--format=csv,noheader'],text=True).strip())
    write_json(a.output/'result.json', result)
    print(json.dumps(dict(condition=a.condition, ppl={s:q['perplexity'] for s,q in quality.items()})), flush=True)


if __name__ == '__main__':
    main()
