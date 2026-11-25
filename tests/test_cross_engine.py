import unittest


class CrossEngineTests(unittest.TestCase):
    def test_transfer_probes_and_hybrid_placement_are_required(self):
        from harpq.cross_engine import control_witness
        err=('NVIDIA GeForce RTX 4090\noffloaded 14/33 layers to GPU\nCPU_Mapped model buffer\nCUDA0 model buffer\n'
             'scope_malloc 16 0\nscope_malloc 2561 2\nscope_malloc 16 0\nscope_read_bytes 20\nscope_read_bytes 30\n')
        self.assertEqual(control_witness('q4',err),([0,2,0],[20,30]))
        for k,msg in [('q6',err),('q4',err.replace('2561 2','2561 0')),('q4',err.replace('CPU_Mapped','CUDA0'))]:
            with self.assertRaises(ValueError):control_witness(k,msg)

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
