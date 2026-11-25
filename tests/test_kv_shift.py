import unittest
from harpq.kv_shift import prefix,starts,allowance


class KVShiftTests(unittest.TestCase):
    def test_only_kv_third_stage_moves_and_total_is_preserved(self):
        for n in ('model.layers.0.self_attn.k_proj','model.layers.31.self_attn.v_proj',
                  'model.layers.7.self_attn.q_proj','model.layers.3.mlp.up_proj'):
            old=[prefix('uniform',n,i) for i in range(8)];new=[prefix('shift',n,i) for i in range(8)]
            self.assertEqual(old,[2]+[3]*7)
            self.assertEqual(new,[3]*7+[2] if n.endswith(('.k_proj','.v_proj')) else old)
            self.assertEqual(sorted(old),sorted(new))

    def test_hard_cap_and_uncertain_inputs_refused(self):
        costs=(100,200,300,400)
        self.assertEqual(allowance('shift',0,costs,70,270),270)
        self.assertEqual(allowance('shift',7,costs,70,230),230)
        for args in [('shift',0,costs,70,269),('bad',1,costs,70,500),('shift',8,costs,70,500),
                     ('shift',7,(100,200),70,500),('shift',7,costs,101,500)]:
            with self.assertRaises(ValueError):allowance(*args)
        with self.assertRaises(ValueError):prefix('shift','lm_head',0)

    def test_window_never_reuses_old_interval(self):
        s=starts(334660,[])
        self.assertEqual(len(s),32)
        with self.assertRaises(ValueError):starts(334660,[s[1]+64])
        with self.assertRaises(ValueError):starts(334660,[s[1]-128])
