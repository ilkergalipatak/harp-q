import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from harpq.w4_artifacts import (artifact_plan, validate_plan, validate_pair, snapshot_files,
                                verify_files, inspect_packs)
from harpq.chunk_container import write_chunked_container
from harpq.model_pilot import storage_bytes
from harpq.quantization import quantize_progressive
from harpq.w4_protocol import SEEDS, conditions, GPTQ_SETTINGS, UPSTREAM_COMMIT, UPSTREAM_HASHES


class W4ArtifactTests(unittest.TestCase):
    def pair(self):
        names = ['model.layers.0.self_attn.q_proj', 'model.layers.0.mlp.down_proj']
        collection = dict(seed=SEEDS[0], protocol_sha256='a'*64, calibration_ids_sha256='b'*64,
            entries=[dict(name=n, observed_tokens=65536, sampled_tokens=256) for n in names])
        harpq = dict(method='diagonal', collection_sha256='c'*64,
                     matrices=[dict(name=n) for n in names])
        gptq = dict(condition='gptq4', seed=SEEDS[0], protocol_sha256='a'*64,
            calibration_ids_sha256='b'*64, calibration_coverage={n:65536 for n in names},
            matrices=[dict(name=n) for n in names], settings=GPTQ_SETTINGS.copy(),
            upstream=dict(commit=UPSTREAM_COMMIT, sha256=UPSTREAM_HASHES.copy()),
            true_sequential=True, unquantized_replay_max_abs=0.0,
            grid_calculation_dtype='float32', weight_dtype='float16',
            physical_w4_bytes=None, artifact_encoding='dense_fp16_replay_not_compressed')
        return dict(seed=SEEDS[0], names=names, protocol_sha256='a'*64,
                    calibration_sha256='b'*64, collection_sha256='c'*64,
                    collection=collection, harpq=harpq, gptq=gptq)

    def test_twenty_frozen_bindings(self):
        plan = artifact_plan()
        validate_plan(plan)
        self.assertEqual(set(plan), set(conditions()))
        for seed in SEEDS:
            for p in range(1, 5):
                self.assertEqual(plan[f'harpq{p}_{seed}'], dict(artifact=f'harpq-{seed}', prefix=p))
        self.assertEqual(plan['fp16'], dict(artifact=None, prefix=None))
        self.assertEqual(plan['legacy2']['prefix'], 2)

    def test_missing_condition_or_swapped_prefix_rejected(self):
        plan = artifact_plan()
        del plan[f'harpq1_{SEEDS[0]}']
        with self.assertRaises(ValueError):
            validate_plan(plan)
        plan = artifact_plan()
        plan[f'harpq2_{SEEDS[0]}']['prefix'] = 4
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_valid_pair(self):
        validate_pair(**self.pair())

    def test_wrong_seed_tokens_source_or_budget_rejected(self):
        changes = [('collection', 'seed', SEEDS[1]), ('gptq', 'seed', SEEDS[1]),
            ('collection', 'calibration_ids_sha256', 'd'*64), ('gptq', 'protocol_sha256', 'd'*64),
            ('harpq', 'collection_sha256', 'd'*64), ('harpq', 'method', 'joint'),
            ('gptq', 'true_sequential', False), ('gptq', 'unquantized_replay_max_abs', 1e-5),
            ('gptq', 'grid_calculation_dtype', 'float16'), ('gptq', 'physical_w4_bytes', 123),
            ('gptq', 'settings', dict(GPTQ_SETTINGS, percdamp=.1)),
            ('gptq', 'upstream', dict(commit='bad', sha256=UPSTREAM_HASHES))]
        for field, key, value in changes:
            args = self.pair()
            args[field][key] = value
            with self.assertRaises(ValueError, msg=f'{field}.{key}'):
                validate_pair(**args)
        for field in ('harpq', 'gptq'):
            args = self.pair()
            args[field]['matrices'].pop()
            with self.assertRaises(ValueError):
                validate_pair(**args)
        args = self.pair()
        args['collection']['entries'][0]['observed_tokens'] = 2048
        with self.assertRaises(ValueError):
            validate_pair(**args)
        args = self.pair()
        args['gptq']['calibration_coverage'][args['names'][0]] = 2048
        with self.assertRaises(ValueError):
            validate_pair(**args)

    def test_snapshot_detects_mutation_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'index').write_bytes(b'original')
            record = snapshot_files(root, ['index'])
            verify_files(record)
            (root/'index').write_bytes(b'modified')
            with self.assertRaises(ValueError):
                verify_files(record)
            (root/'index').unlink()
            with self.assertRaises(FileNotFoundError):
                verify_files(record)

    def test_paths_cannot_escape_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'artifact'
            root.mkdir()
            (Path(tmp)/'outside').write_bytes(b'x')
            (root/'link').symlink_to(Path(tmp)/'outside')
            for filename in ('../outside', str(Path(tmp)/'outside'), 'link'):
                with self.assertRaises(ValueError):
                    snapshot_files(root, [filename])

    def packs(self, root):
        matrix = quantize_progressive(np.random.default_rng(3).normal(0, .1, (128, 128)))
        write_chunked_container(root/'matrix-000', {'w':matrix})
        record = dict(name='w', shape=[128,128], folder='matrix-000',
                      storage=[storage_bytes(root/'matrix-000', p) for p in range(1,5)])
        (root/'inventory.json').write_text(json.dumps(dict(matrices=[record])))
        return [record]

    def test_packs_all_prefixes_and_actual_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = self.packs(root)
            actual = inspect_packs(root, expected)
            verify_files(actual['snapshot'])
            self.assertEqual(actual['storage'], expected[0]['storage'])
            self.assertEqual(len(actual['matrix_max_abs'][0]), 4)
            self.assertTrue(all(np.isfinite(actual['matrix_max_abs'][0])))
            expected[0]['storage'][1]['selected_logical_bytes'] += 1
            with self.assertRaises(ValueError):
                inspect_packs(root, expected)

    def test_pack_corruption_and_geometry_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = self.packs(root)
            expected[0]['shape'] = [128,256]
            with self.assertRaises(ValueError):
                inspect_packs(root, expected)
            expected[0]['shape'] = [128,128]
            manifest = json.loads((root/'matrix-000'/'manifest.json').read_text())
            pack = root/'matrix-000'/next(p['name'] for p in manifest['packs'] if p['size'] > 0)
            data = bytearray(pack.read_bytes())
            data[0] ^= 1
            pack.write_bytes(data)
            with self.assertRaises(ValueError):
                inspect_packs(root, expected)


if __name__ == '__main__':
    unittest.main()
