import unittest


class ForwardPhasesTest(unittest.TestCase):
    def test_paired_means_add_without_adding_unpaired_quantiles(self):
        from harpq.forward_phases import split
        b={i:(2,[100.]*8) for i in range(40,48)}
        a={i:(2.1 if i%2 else 1.9,[90.]*8) for i in reversed(range(40,48))}
        v=split(a,b)
        self.assertAlmostEqual(v['mean_request_delta_ms'],0)
        self.assertAlmostEqual(v['mean_prefill_delta_ms'],80)
        self.assertEqual(v['mean_decode_sum_delta_ms'],-80)
        self.assertEqual(v['decode_wins'],64)
        self.assertEqual(v['median_position_delta_ms'],[-10.]*8)
        for wrong in ({**b,40:(.7,[100.]*8)},{**b,40:(2,[100.]*7)}):
            with self.assertRaises(ValueError):split(wrong,b)
