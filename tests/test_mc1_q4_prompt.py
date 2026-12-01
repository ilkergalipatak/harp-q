import unittest
import numpy as np


class ConventionalPromptScore(unittest.TestCase):
    def test_forward_and_reverse_use_identical_causal_inputs_never_the_last_label(self):
        from harpq.mc1_q4_prompt import request
        rows=np.arange(8*17).reshape(8,17)
        for rev in (False,True):
            ids=list(map(int,request(rows,rev).split()))
            self.assertEqual(ids,(rows[::-1] if rev else rows)[:,:16].flatten().tolist())
        for bad in (rows[:-1],rows.astype('f'),rows-1):
            with self.assertRaises(ValueError):request(bad,False)

    def test_reordered_quality_control_requires_all_float_bits(self):
        from harpq.mc1_q4_prompt import control
        a=np.arange(8*16*3,dtype='f4').reshape(8,16,3);b=a[::-1].copy()
        control(a,b)
        b[-1,0,0]=-0.
        with self.assertRaises(ValueError):control(a,b)
