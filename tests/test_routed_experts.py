import unittest

from harpq.routed_experts import expert_spans, expected_calls, fixture_matrix, split_read_evidence


class RoutedTests(unittest.TestCase):
    def test_empty_group_does_not_request_a_weight_and_groups_keep_order(self):
        self.assertEqual(expert_spans(0), ())
        self.assertEqual(expert_spans(1), ((0, 1),))
        self.assertEqual(expert_spans(8), ((0, 8),))
        self.assertEqual(expert_spans(17), ((0, 8), (8, 16), (16, 17)))
        for bad in (True, -1, 1.5):
            with self.assertRaises(ValueError): expert_spans(bad)

    def test_one_token_requires_only_two_complete_experts(self):
        calls = expected_calls([(6, 2)])
        self.assertEqual(calls, [(e, w, 1) for e in (2, 6) for w in ('w1','w3','w2')])
        self.assertEqual(fixture_matrix(6,'w3'), 'model.layers.6.mlp.up_proj')
        self.assertEqual(fixture_matrix(2,'w1'), 'model.layers.2.mlp.gate_proj')
        self.assertEqual(fixture_matrix(2,'w2'), 'model.layers.2.mlp.down_proj')

    def test_overlap_reuses_weights_only_within_bounded_group(self):
        calls = expected_calls([(0, 7)] * 8 + [(3, 0)])
        self.assertEqual([(e,n) for e,w,n in calls if w=='w2'], [(0,8),(0,1),(3,1),(7,8)])
        for bad in ([], [(1,1)], [(1,8)], [(True,2)], [(1,)], [(2,3,4)]):
            with self.assertRaises(ValueError): expected_calls(bad)

    def test_process_read_residual_is_never_attributed_to_expert_packets(self):
        self.assertEqual(split_read_evidence([4096,8192],[4096,12288],20480,first=True),
                         dict(packet_bytes=12288,process_bytes=20480,
                              per_call_process_bytes=[4096,12288],outside_projection_bytes=4096))
        with self.assertRaises(ValueError): split_read_evidence([4096,8192],[4096,12288],20480)
        with self.assertRaises(ValueError): split_read_evidence([4096,8192],[8192,4096],12288,first=True)
        with self.assertRaises(ValueError): split_read_evidence([4096],[8192],4096,first=True)
