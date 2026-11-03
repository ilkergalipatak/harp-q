"""Recompute all B1 quality gates from raw windows; optional payload re-verification on Linux."""
import argparse
import json
from pathlib import Path

from harpq.integrity import sha256_file
from harpq.w4_artifacts import artifact_plan, validate_plan, verify_files
from harpq.w4_evidence import summarize, validate_runtime_measurements
from harpq.w4_protocol import conditions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--artifact-sha256', required=True)
    p.add_argument('--verify-payloads', action='store_true', help='Require original Linux artifact paths')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if sha256_file(a.artifacts) != a.artifact_sha256:
        raise ValueError('artifact set hash mismatch')
    catalog = json.loads(a.artifacts.read_text())
    protocol_path = a.artifacts.parent/'protocol'/'protocol.json'
    if sha256_file(protocol_path) != catalog['protocol_sha256']:
        raise ValueError('frozen protocol file hash mismatch')
    protocol = json.loads(protocol_path.read_text())
    if protocol['tokens_sha256'] != catalog['tokens_sha256']:
        raise ValueError('frozen protocol token identity mismatch')
    validate_plan(catalog['plan'])
    expected_artifacts = {v['artifact'] for v in artifact_plan().values() if v['artifact']}
    if catalog['schema'] != 'harpq-w4-artifact-set-v1' or set(catalog['artifacts']) != expected_artifacts:
        raise ValueError('incomplete artifact set')
    paths = {name:a.results/f'result-{name}'/'result.json' for name in conditions()}
    if set(a.results.glob('result-*/result.json')) != set(paths.values()):
        raise ValueError('missing or unexpected B1 result file')
    records = []
    for name, path in paths.items():
        record = json.loads(path.read_text())
        if (record['schema'] != 'harpq-w4-result-v1' or record['condition'] != name
                or record['artifact_set_sha256'] != a.artifact_sha256
                or record['protocol_sha256'] != catalog['protocol_sha256']
                or record['tokens_sha256'] != catalog['tokens_sha256']
                or record['model_revision'] != protocol['model_revision']
                or record['dataset_revision'] != protocol['dataset_revision']
                or record['model_parameter_bytes'] != catalog['model_parameter_bytes']
                or record['baseline_physical_w4_bytes'] is not None):
            raise ValueError('result identity/provenance mismatch')
        binding = catalog['plan'][name]
        expected_storage = None
        if binding['prefix'] is not None:
            expected_storage = dict(catalog['artifacts'][binding['artifact']]['storage'][binding['prefix']-1])
            expected_storage['plus_remaining_fp16_parameters_bytes'] = (
                expected_storage['selected_total_bytes'] + catalog['unquantized_parameter_bytes'])
        if record['harpq_storage'] != expected_storage:
            raise ValueError('reported artifact byte accounting mismatch')
        validate_runtime_measurements(record)
        records.append(record)
    summary = summarize(records)
    environment = ('gpu','nvidia_smi','torch_version','torch_cuda','latency_settings')
    if any(r[k] != records[0][k] for r in records for k in environment):
        raise ValueError('runtime environment changed between conditions')
    if a.verify_payloads:
        for item in catalog['artifacts'].values():
            verify_files(item['snapshot'])
        for snapshot in catalog['evidence'].values():
            verify_files(snapshot)
    summary.update(artifact_payloads_reverified=a.verify_payloads,
        result_file_sha256={name:sha256_file(path) for name,path in paths.items()},
        environment={k:records[0][k] for k in environment},
        runtime_diagnostics={r['condition']:dict(
            ttft_median_ms=r['latency']['ttft_median_ms'], itl_median_ms=r['latency']['itl_median_ms'],
            itl_p95_ms=r['latency']['itl_p95_ms'], quality_cuda_peak=r['quality_cuda_peak'],
            latency_cuda_peak=r['latency']['cuda_peak'], rss_bytes=r['process_rss_high_water_bytes'])
            for r in records})
    with a.output.open('x') as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(triage_pass=summary['triage_pass'], conditions=len(records),
                          original_payloads_reverified=a.verify_payloads)))


if __name__ == '__main__':
    main()
