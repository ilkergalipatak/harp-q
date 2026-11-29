import unittest
import numpy as np
from harpq.mixtral_e6_clock import ORDER, paired


class ClockTests(unittest.TestCase):
    def test_crossover_is_balanced_by_arm(self):
        for arm in ('trace33','trace32'):
            self.assertEqual([m for a,m in ORDER[0] if a==arm],
                             [m for a,m in reversed(ORDER[1]) if a==arm])
            self.assertEqual({m for a,m in ORDER[0] if a==arm},{'fixed','swap'})

    def test_paired_windows_and_opposed_repeats(self):
        x=np.full((2,24,32),10000000)
        z=paired(x,x//2)
        self.assertEqual(z['fixed']['mean_ms'],10.)
        self.assertEqual(z['speedup'],2.)
        self.assertEqual(z['paired_ci_ms'],[-5.,-5.])
        self.assertTrue(z['faster'])
        y=x//2; y[1]=x[1]+1
        self.assertFalse(paired(x,y)['faster'])
        with self.assertRaises(ValueError): paired(x[:1],y)
        with self.assertRaises(ValueError): paired(0*x,y)
