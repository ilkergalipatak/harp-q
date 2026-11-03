import copy
import unittest
import numpy as np

from harpq.representation_protocol import make_protocol, validate_protocol, matrix_names
from harpq.w4_protocol import SEEDS, diagnostic_rows, token_hash


class RepresentationProtocolTests(unittest.TestCase):
    def inputs(self, blocks=800):
        tokens = np.arange(blocks*512+11, dtype=np.int64)
        calibration = {str(seed):np.sort(np.random.Generator(np.random.PCG64(seed)).choice(
            np.arange(4,blocks),128,replace=False)).tolist() for seed in SEEDS}
        identity = dict(source_commit='a'*40, b1_protocol_sha256='b'*64,
                        b1_artifacts_sha256='c'*64, train_sha256='d'*64,
                        model_revision='e'*40, dataset_revision='f'*40)
        return tokens, calibration, identity

    def test_selection_is_fixed_disjoint_global_and_replayable(self):
        tokens, calibration, identity = self.inputs()
        protocol, windows = make_protocol(tokens,calibration,identity)
        again, repeated = make_protocol(tokens,calibration,identity)
        self.assertEqual(protocol,again)
        np.testing.assert_array_equal(windows,repeated)
        excluded = set(range(4)).union(*map(set,calibration.values()))
        available = np.array(sorted(set(range(800))-excluded))
        expected = np.sort(np.random.Generator(np.random.PCG64(20261106)).choice(
            available,64,replace=False))
        self.assertEqual(protocol['probe_blocks'],expected.tolist())
        self.assertFalse(excluded.intersection(expected))
        np.testing.assert_array_equal(windows,tokens[expected[:,None]*512+np.arange(512)])
        self.assertEqual(windows.shape,(64,512))
        self.assertEqual(protocol['sample_rows'],diagnostic_rows(32768).tolist())
        self.assertEqual(protocol['probe_token_sha256'],token_hash(windows))
        validate_protocol(protocol,windows)

    def test_exact_matrix_condition_and_prefix_coverage(self):
        names = matrix_names()
        self.assertEqual(len(names),21)
        self.assertEqual(names[0],'model.layers.0.self_attn.q_proj')
        self.assertEqual(names[-1],'model.layers.21.mlp.down_proj')
        self.assertEqual({int(n.split('.')[2]) for n in names},{0,10,21})
        protocol, _ = make_protocol(*self.inputs())
        self.assertEqual(protocol['conditions'],['A05','A10','S05','S10'])
        self.assertEqual(protocol['prefixes'],[1,2])
        self.assertEqual(protocol['calibration_seed'],20261103)

    def test_mutated_identity_coverage_seed_tokens_and_overlap_fail(self):
        protocol, windows = make_protocol(*self.inputs())
        mutants = dict(matrices=matrix_names()[:-1], conditions=['A05','S05'],prefixes=[2],
                       probe_seed=1, calibration_seed=20261105, sample_rows=list(range(256)),
                       probe_blocks=[0]*64, observed_tokens=256, sampled_tokens=32768,
                       probe_token_sha256='0'*64, extra=True)
        for field,value in mutants.items():
            bad = copy.deepcopy(protocol); bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_protocol(bad,windows)
        for bad in (windows[:63],windows.astype(float),windows+1):
            with self.assertRaises(ValueError):
                validate_protocol(protocol,bad)

    def test_short_invalid_or_incomplete_source_data_fail_without_shrinking(self):
        with self.assertRaises(ValueError):
            make_protocol(*self.inputs(132))
        tokens, calibration, identity = self.inputs()
        for bad in (tokens.astype(float),tokens.reshape(1,-1),np.array([-1])):
            with self.assertRaises(ValueError):
                make_protocol(bad,calibration,identity)
        for bad in ({},calibration|{str(SEEDS[0]):[4]*128}):
            with self.assertRaises(ValueError):
                make_protocol(tokens,bad,identity)
        for bad in ({},identity|{'source_commit':'unknown'}):
            with self.assertRaises(ValueError):
                make_protocol(tokens,calibration,bad)


if __name__ == '__main__':
    unittest.main()
