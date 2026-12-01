import unittest
import numpy as np
from harpq.marian_local_parent import training_groups,wire,unwire,teacher_summary

class LocalParent(unittest.TestCase):
    def test_corrected_dynamic_needs_both_paired_contrasts(self):
        lens=[2,3]; docs=['x','y']
        scores={'ordinary-dynamic':[4,6],'ordinary-static':[5,7],
                'local-static':[3,5],'local-dynamic':[3.5,5.5]}
        self.assertFalse(teacher_summary(docs,lens,scores)['advance'])
        scores['local-dynamic']=[2.5,4]
        self.assertTrue(teacher_summary(docs,lens,scores)['advance'])
    def test_all_groups_of_each_transposed_input_row_travel_together(self):
        x=training_groups().reshape(128,4)
        self.assertTrue(x[::2].all());self.assertFalse(x[1::2].any())
        self.assertEqual(int(x.sum())*128,32768)
    def test_six_local_tables_only_with_zero_padding(self):
        a=np.tile(np.arange(8,dtype='f2'),(6,1));b=wire(a);self.assertEqual(len(b),4096)
        np.testing.assert_array_equal(unwire(b),a)
        with self.assertRaises(ValueError):unwire(b[:-1]+b'x')
        a[0,0]=1
        with self.assertRaises(ValueError):wire(a)
