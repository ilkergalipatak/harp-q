import unittest
import numpy as np
from harpq.granite_gguf import inverse_rope,bf16_bits,compare_scores


class GgufTests(unittest.TestCase):
    def test_memory_proof_requires_real_model_debit_and_negative_control(self):
        from harpq.granite_gguf import budget_record
        probe="GXPROBE 671088640 419430400 2\n"
        good=probe+"GXBUDGET 671088640 542933056 542933056 0 0 0\n"
        self.assertEqual(budget_record(good,True)["peak"],542933056)
        with self.assertRaises(ValueError):budget_record(good,False)
        with self.assertRaises(ValueError):budget_record(good.replace("542933056","4096"),True)
        with self.assertRaises(ValueError):budget_record(good.replace(" 0 0 0"," 0 1 0"),True)
        with self.assertRaises(ValueError):budget_record(good.replace(" 2\n"," 0\n"),True)

    def test_inverse_layout_uses_correct_head_and_full_payload(self):
        a=np.arange(24).reshape(8,3)
        interleaved=a[[0,2,1,3,4,6,5,7]]
        np.testing.assert_array_equal(inverse_rope(interleaved,2),a)
        self.assertFalse(np.array_equal(inverse_rope(interleaved,1),a))
        bits=np.array([0x8000,0x3f80,0x40c0],dtype="<u2")
        exact=(bits.astype("<u4")<<16).view("<f4")
        np.testing.assert_array_equal(bf16_bits(exact,"F32"),bits)
        with self.assertRaises(ValueError):bf16_bits(np.array([1.000001],dtype="<f4"),"F32")

    def test_shift_invariant_parity_checks_all_rows_not_just_argmax(self):
        x=np.tile(np.linspace(-2,2,49152,dtype="f4"),(14,1));x[:,-1]=8
        self.assertTrue(compare_scores(x,x+10)["pass_all"])
        y=x.copy();y[7,0]=20
        r=compare_scores(x,y)
        self.assertFalse(r["pass_all"]);self.assertEqual(r["stable_misses"],[7])
        with self.assertRaises(ValueError):compare_scores(x[:,:32000],x[:,:32000])
