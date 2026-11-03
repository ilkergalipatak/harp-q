"""Independent B1 arithmetic/pairing checks. No torch, fitting, seed selection or tuning."""
import math
import numpy as np

from .model_pilot import quality_summary
from .w4_protocol import SEEDS, conditions

SETTINGS = dict(seed=20261101, batch=1, dtype='float16', attention='eager', tf32=False,
                targets_per_split=32768, windows_per_split=64, threads=8)


def validate_runtime_measurements(record):
    """Check diagnostic dense-replay timings; never interpret them as compressed speedups."""
    expected = dict(prompt_tokens=128, output_tokens=32, warmup_requests=1,
        measured_requests=3, eos_termination=False,
        timing_scope='synchronized_forward_argmax_excludes_loading_and_validation')
    if record['latency_settings'] != expected:
        raise ValueError('wrong diagnostic timing protocol')
    latency = record['latency']
    if len(latency['trials']) != 3:
        raise ValueError('three measured requests required')
    warmup = latency['warmup']
    for trial in [warmup, *latency['trials']]:
        if (len(trial['itl_ms']) != 31 or len(trial['output_token_ids']) != 32
                or trial['output_token_ids'] != warmup['output_token_ids']
                or any(not math.isfinite(v) or v <= 0 for v in [trial['ttft_ms'], *trial['itl_ms']])
                or not math.isclose(trial['total_forward_argmax_ms'],
                    math.fsum([trial['ttft_ms'], *trial['itl_ms']]), rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError('invalid/inconsistent diagnostic generation trial')
    itl = [v for t in latency['trials'] for v in t['itl_ms']]
    recomputed = dict(ttft_median_ms=float(np.median([t['ttft_ms'] for t in latency['trials']])),
                      itl_median_ms=float(np.median(itl)), itl_p95_ms=float(np.percentile(itl,95)))
    if any(not math.isclose(latency[k],v,rel_tol=1e-12,abs_tol=1e-12) for k,v in recomputed.items()):
        raise ValueError('reported latency disagrees with measured trials')
    for peak in (record['quality_cuda_peak'], latency['cuda_peak']):
        if any(type(peak[k]) is not int or peak[k] <= 0 for k in ('allocated_bytes','reserved_bytes')):
            raise ValueError('invalid CUDA peak counters')
        if peak['reserved_bytes'] < peak['allocated_bytes']:
            raise ValueError('CUDA reserved peak below allocated peak')
    if type(record['process_rss_high_water_bytes']) is not int or record['process_rss_high_water_bytes'] <= 0:
        raise ValueError('invalid process RSS peak')


def summarize(records):
    names = [record['condition'] for record in records]
    if len(set(names)) != len(names) or set(names) != set(conditions()):
        raise ValueError('B1 requires exactly all20 conditions')
    by_name = {record['condition']: record for record in records}
    first = by_name['fp16']
    shared = ('protocol_sha256', 'artifact_set_sha256', 'tokens_sha256', 'source_commit',
              'model_revision', 'dataset_revision', 'model_parameter_bytes')
    for record in records:
        if any(record[k] != first[k] for k in shared):
            raise ValueError('mispaired B1 provenance/model memory')
        expected_backend = 'torch_dense_fp16' if record['condition'] == 'fp16' else 'torch_dense_reconstruction'
        if (record['native_harpq_execution'] is not False or record['execution_backend'] != expected_backend
                or record['ssd_bytes_per_token'] is not None or record['h2d_bytes_per_token'] is not None
                or record['settings'] != SETTINGS):
            raise ValueError('unsupported backend/runtime claim')
        if set(record['quality']) != {'validation', 'test'}:
            raise ValueError('both held-out splits required')
        for measured in record['quality'].values():
            totals = measured['window_nll_sum_count']
            if len(totals) != 64 or any(n != 512 for _, n in totals):
                raise ValueError('wrong B1 target/window counts')
            expected = quality_summary(totals)
            if any(not math.isclose(measured[k], value, rel_tol=1e-12, abs_tol=1e-12)
                   for k, value in expected.items()):
                raise ValueError('reported metrics disagree with window sums')
    paired, gates = {}, []
    def compare(candidate, reference):
        key = f'{candidate}:{reference}'
        paired[key] = {}
        for split in ('validation', 'test'):
            a, b = (by_name[name]['quality'][split] for name in (candidate, reference))
            deltas = [(x-y)/n for (x, n), (y, _) in zip(
                a['window_nll_sum_count'], b['window_nll_sum_count'])]
            paired[key][split] = dict(mean_nll_delta=math.fsum(deltas)/64,
                window_mean_nll_deltas=deltas, ppl_ratio=a['perplexity']/b['perplexity'])
        return paired[key]
    for seed in SEEDS:
        low, high, gptq = f'harpq2_{seed}', f'harpq4_{seed}', f'gptq4_{seed}'
        for candidate, reference in ((low, gptq), (low, 'rtn4'), (low, 'grid_rtn4'), (high, 'fp16')):
            for split, values in compare(candidate, reference).items():
                gates.append(dict(candidate=candidate, reference=reference, split=split,
                                  ppl_ratio=values['ppl_ratio'], passed=values['ppl_ratio'] <= 1.05))
        for candidate, reference in ((low, 'legacy2'), (low, 'c1diag2'), (gptq, 'grid_rtn4')):
            compare(candidate, reference)
    ranges = {}
    for method in ('harpq1', 'harpq2', 'harpq3', 'harpq4', 'gptq4'):
        ranges[method] = {}
        for split in ('validation', 'test'):
            values = [by_name[f'{method}_{seed}']['quality'][split]['perplexity'] for seed in SEEDS]
            ranges[method][split] = dict(values=values, min=min(values), max=max(values))
    return dict(schema='harpq-w4-summary-v1', conditions={
        name: {s: r['quality'][s]['perplexity'] for s in ('validation', 'test')}
        for name, r in by_name.items()}, paired_nll=paired, seed_ranges=ranges,
        gates=gates, triage_pass=all(g['passed'] for g in gates),
        provenance={k: first[k] for k in shared},
        limitations=['dense FP16 replay, not compressed/offloaded execution',
                     'three calibration samples, not independent test corpora',
                     '5% engineering triage, not statistical non-inferiority or novelty evidence'])
