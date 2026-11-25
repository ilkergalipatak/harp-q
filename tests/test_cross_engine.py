import unittest


class CrossEngineTests(unittest.TestCase):
    def test_fixed_control_order(self):
        from harpq.cross_engine import cases, name
        self.assertEqual([name(*c) for c in cases()],[
            'cross32-7-q4-A','cross32-7-q6-A','cross32-7-q6-B','cross32-7-q4-B',
            'cross32-31-q4-A','cross32-31-q6-A','cross32-31-q6-B','cross32-31-q4-B'])
        with self.assertRaises(ValueError):name(0,'q6','A')

    def test_equal_horizon_is_not_equal_text_or_own_finish(self):
        from harpq.cross_engine import horizons
        rows=dict(a=dict(tokens=[9,8,2],launch_to_token_ns=12,decode_ns=[4,6]),
                  b=dict(tokens=[3,2],launch_to_token_ns=20,decode_ns=[3]))
        h=horizons(rows)
        self.assertEqual(h['length'],2)
        self.assertEqual(h['arms']['a'],dict(count=3,stop='eos',first_ns=12,matched_ns=16,finish_ns=22,median_decode_ns=5))
        rows['b'].update(tokens=[2],decode_ns=[])
        h=horizons(rows)
        self.assertEqual(h['arms']['a']['matched_ns'],12)
        self.assertIsNone(h['arms']['b']['median_decode_ns'])
        rows['b']['decode_ns']=[1]
        with self.assertRaises(ValueError):horizons(rows)
