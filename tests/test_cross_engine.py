import unittest


class CrossEngineTests(unittest.TestCase):
    def test_incremental_score_wire_contains_only_observed_input_history(self):
        from harpq.cross_engine import incremental_wire
        self.assertEqual(incremental_wire([1]*16,[5,6,2]).split(),[b'3']+[b'1']*16+[b'5',b'6'])
        self.assertEqual(len(incremental_wire([1]*16,[2]).split()),17)
        with self.assertRaises(ValueError):incremental_wire([1]*16,[2,5])

    def test_score_panel_never_feeds_its_own_answer_and_changes_only_future_padding(self):
        from harpq.cross_engine import score_panel
        h=[([1]*16,[9,2]),([4]*16,[2]),([5]*16,[3]*32),([6]*16,[8,7,2])]
        panel,lengths=score_panel(h)
        self.assertEqual((len(panel),lengths),(8,[17,16,47,18]))
        for i,(prompt,tokens) in enumerate(h):
            n=lengths[i]
            self.assertEqual(panel[i][:n],prompt+tokens[:-1])
            self.assertEqual(panel[i][:n],panel[i+4][:n])
            self.assertEqual(len(panel[i]),128)
            self.assertNotEqual(panel[i][n:],panel[i+4][n:])
        with self.assertRaises(ValueError):score_panel(h[:3])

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
