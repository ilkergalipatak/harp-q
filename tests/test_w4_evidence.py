import copy
import math
import unittest

from harpq.model_pilot import quality_summary
from harpq.w4_protocol import SEEDS, conditions
from harpq.w4_evidence import summarize, validate_runtime_measurements


def results():
    records = []
    for name in conditions():
        mean = 2.0
        if name.startswith('harpq2_'):
            mean += math.log(1.04)
        elif name.startswith('harpq1_'):
            mean = 10.0  # Retain even unusable but finite low-prefix quality.
        totals = [(mean*512, 512)]*64
        q = dict(**quality_summary(totals), window_nll_sum_count=totals)
        records.append(dict(condition=name, quality=dict(validation=copy.deepcopy(q), test=copy.deepcopy(q)),
            protocol_sha256='a'*64, artifact_set_sha256='b'*64, tokens_sha256='c'*64,
            source_commit='d'*40, model_revision='e'*40, dataset_revision='f'*40,
            settings=dict(seed=20261101, batch=1, dtype='float16', attention='eager', tf32=False,
                          targets_per_split=32768, windows_per_split=64, threads=8),
            native_harpq_execution=False, model_parameter_bytes=2200096768,
            execution_backend='torch_dense_fp16' if name == 'fp16' else 'torch_dense_reconstruction',
            ssd_bytes_per_token=None, h2d_bytes_per_token=None))
    return records


class W4EvidenceTests(unittest.TestCase):
    def runtime_record(self):
        def trial(ttft, itl):
            return dict(ttft_ms=ttft, itl_ms=[itl]*31, output_token_ids=list(range(32)),
                        total_forward_argmax_ms=ttft+31*itl)
        return dict(latency=dict(warmup=trial(19.,9.), trials=[trial(20.,10.),trial(21.,11.),trial(22.,12.)],
            ttft_median_ms=21., itl_median_ms=11., itl_p95_ms=12.,
            cuda_peak=dict(allocated_bytes=1000,reserved_bytes=2000)),
            quality_cuda_peak=dict(allocated_bytes=3000,reserved_bytes=4000),
            process_rss_high_water_bytes=8000,
            latency_settings=dict(prompt_tokens=128, output_tokens=32, warmup_requests=1,
                measured_requests=3, eos_termination=False,
                timing_scope='synchronized_forward_argmax_excludes_loading_and_validation'))

    def test_diagnostic_timing_recomputed(self):
        validate_runtime_measurements(self.runtime_record())

    def test_timing_tamper_counts_or_nondeterminism_rejected(self):
        for field in ('ttft_median_ms', 'itl_median_ms', 'itl_p95_ms'):
            record = self.runtime_record()
            record['latency'][field] += 1
            with self.assertRaises(ValueError):
                validate_runtime_measurements(record)
        for key,value in [('itl_ms',[1.]*30), ('ttft_ms',float('nan')),
                          ('output_token_ids',[0]*32), ('total_forward_argmax_ms',0.)]:
            record = self.runtime_record()
            record['latency']['trials'][0][key] = value
            with self.assertRaises(ValueError):
                validate_runtime_measurements(record)

    def test_invalid_memory_or_timing_protocol_rejected(self):
        record = self.runtime_record()
        record['quality_cuda_peak']['reserved_bytes'] = 1
        with self.assertRaises(ValueError):
            validate_runtime_measurements(record)
        record = self.runtime_record()
        record['latency_settings']['prompt_tokens'] = 64
        with self.assertRaises(ValueError):
            validate_runtime_measurements(record)

    def test_gate_all_seeds_and_paired_nll(self):
        result = summarize(results())
        self.assertTrue(result['triage_pass'])
        self.assertEqual(len(result['conditions']), 20)
        delta = result['paired_nll'][f'harpq2_{SEEDS[0]}:gptq4_{SEEDS[0]}']['test']
        self.assertAlmostEqual(delta['mean_nll_delta'], math.log(1.04))
        self.assertEqual(len(delta['window_mean_nll_deltas']), 64)
        self.assertAlmostEqual(result['seed_ranges']['harpq2']['validation']['min'], math.exp(2)*1.04)

    def test_one_bad_seed_or_split_fails_not_best_seed(self):
        for name in (f'harpq2_{SEEDS[2]}', f'harpq4_{SEEDS[1]}'):
            data = results()
            q = next(x for x in data if x['condition'] == name)['quality']['test']
            totals = [(3*512, 512)]*64
            q.update(**quality_summary(totals), window_nll_sum_count=totals)
            self.assertFalse(summarize(data)['triage_pass'])

    def test_missing_duplicate_or_wrong_pairing_rejected(self):
        for data in (results()[:-1], results()+results()[:1]):
            with self.assertRaises(ValueError):
                summarize(data)
        for key in ('protocol_sha256', 'artifact_set_sha256', 'tokens_sha256', 'source_commit',
                    'model_revision', 'dataset_revision', 'model_parameter_bytes'):
            data = results()
            data[-1][key] = 'wrong'
            with self.assertRaises(ValueError, msg=key):
                summarize(data)

    def test_reported_metric_tampering_and_wrong_counts_rejected(self):
        for key in ('nll_sum', 'target_tokens', 'perplexity', 'mean_nll'):
            data = results()
            data[-1]['quality']['test'][key] *= 1.001
            with self.assertRaises(ValueError, msg=key):
                summarize(data)
        for rows in ([(1, 512)]*63, [(1, 511)]*64, [(float('nan'), 512)]*64):
            data = results()
            data[0]['quality']['test']['window_nll_sum_count'] = rows
            with self.assertRaises(ValueError):
                summarize(data)

    def test_wrong_backend_or_runtime_rejected(self):
        for key, value in [('native_harpq_execution', True), ('ssd_bytes_per_token', 1),
                           ('execution_backend', 'native'), ('quality', {})]:
            data = results()
            data[0][key] = value
            with self.assertRaises(ValueError):
                summarize(data)
        data = results()
        data[1]['settings']['tf32'] = True
        with self.assertRaises(ValueError):
            summarize(data)


if __name__ == '__main__':
    unittest.main()
