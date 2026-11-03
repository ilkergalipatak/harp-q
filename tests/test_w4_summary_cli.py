"""Exercise the final executable against small synthetic mirrored evidence, not model data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from harpq.integrity import sha256_file
from harpq.w4_artifacts import artifact_plan, snapshot_files
from test_w4_evidence import results


class W4SummaryCliTests(unittest.TestCase):
    def fixture(self, root):
        records = results()
        plan = artifact_plan()
        payload = root/'payload'
        payload.write_bytes(b'fixture, not model weights')
        snapshot = snapshot_files(root, ['payload'])
        (root/'protocol').mkdir()
        protocol = root/'protocol'/'protocol.json'
        protocol.write_text(json.dumps(dict(model_revision='e'*40, dataset_revision='f'*40,
                                            tokens_sha256='c'*64)))
        storage = [dict(selected_pack_bytes=4096*p, selected_logical_bytes=1000*p,
                        metadata_bytes=200, selected_total_bytes=4096*p+200,
                        full_artifact_bytes=16584) for p in range(1,5)]
        catalog = dict(schema='harpq-w4-artifact-set-v1', plan=plan,
            artifacts={name:dict(storage=storage, snapshot=snapshot)
                       for name in {b['artifact'] for b in plan.values() if b['artifact']}},
            evidence=dict(proof=snapshot), protocol_sha256=sha256_file(protocol), tokens_sha256='c'*64,
            model_parameter_bytes=2200096768, unquantized_parameter_bytes=100)
        artifact_file = root/'artifacts.json'
        artifact_file.write_text(json.dumps(catalog))
        def trial():
            return dict(ttft_ms=20., itl_ms=[10.]*31, output_token_ids=list(range(32)),
                        total_forward_argmax_ms=330.)
        for record in records:
            binding = plan[record['condition']]
            actual_storage = None
            if binding['prefix'] is not None:
                actual_storage = dict(storage[binding['prefix']-1])
                actual_storage['plus_remaining_fp16_parameters_bytes'] = actual_storage['selected_total_bytes']+100
            record.update(schema='harpq-w4-result-v1', artifact_set_sha256=sha256_file(artifact_file),
                protocol_sha256=sha256_file(protocol),
                baseline_physical_w4_bytes=None, harpq_storage=actual_storage,
                gpu='synthetic fixture', nvidia_smi='synthetic fixture', torch_version='fixture', torch_cuda='fixture',
                quality_cuda_peak=dict(allocated_bytes=1000,reserved_bytes=2000),
                process_rss_high_water_bytes=3000,
                latency=dict(warmup=trial(),trials=[trial() for _ in range(3)],
                    cuda_peak=dict(allocated_bytes=1000,reserved_bytes=2000),
                    ttft_median_ms=20.,itl_median_ms=10.,itl_p95_ms=10.),
                latency_settings=dict(prompt_tokens=128,output_tokens=32,warmup_requests=1,
                    measured_requests=3,eos_termination=False,
                    timing_scope='synchronized_forward_argmax_excludes_loading_and_validation'))
            folder = root/f"result-{record['condition']}"
            folder.mkdir()
            (folder/'result.json').write_text(json.dumps(record))
        return [sys.executable, str(Path(__file__).resolve().parents[1]/'scripts'/'summarize_w4.py'),
                '--results',str(root),'--artifacts',str(artifact_file),
                '--artifact-sha256',sha256_file(artifact_file),'--output',str(root/'summary.json')]

    def test_executable_recomputes_and_explicitly_labels_payload_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            command = self.fixture(root)
            run = subprocess.run(command+['--verify-payloads'], capture_output=True, text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            summary = json.loads((root/'summary.json').read_text())
            self.assertTrue(summary['triage_pass'])
            self.assertTrue(summary['artifact_payloads_reverified'])
            self.assertEqual(len(summary['conditions']),20)
            self.assertNotEqual(subprocess.run(command,capture_output=True).returncode,0)

    def test_missing_result_or_changed_payload_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            command = self.fixture(root)
            (root/'payload').write_bytes(b'changed')
            self.assertNotEqual(subprocess.run(command+['--verify-payloads'],capture_output=True).returncode,0)
            self.assertFalse((root/'summary.json').exists())
            (root/'result-fp16'/'result.json').unlink()
            self.assertNotEqual(subprocess.run(command,capture_output=True).returncode,0)
            self.assertFalse((root/'summary.json').exists())

    def test_all_results_agreeing_on_wrong_model_is_not_valid_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            command = self.fixture(root)
            for path in root.glob('result-*/result.json'):
                record = json.loads(path.read_text())
                record['model_revision'] = 'wrong but identical in all20 results'
                path.write_text(json.dumps(record))
            run = subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertFalse((root/'summary.json').exists())

    def test_changed_protocol_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            command = self.fixture(root)
            (root/'protocol'/'protocol.json').write_text('{}')
            self.assertNotEqual(subprocess.run(command,capture_output=True).returncode,0)
            self.assertFalse((root/'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
