import unittest
import numpy as np
from harpq.correction_geometry import summarize


class CorrectionGeometry(unittest.TestCase):
    def test_known_improvement_and_an_inconsistent_dot_product(self):
        a=np.empty((32,64,4));a[:]=[4,1,1,2]
        s=summarize(a);self.assertEqual(s['wins'],32);self.assertEqual(s['ci'],[.25,.25])
        a[3,5,3]=0
        with self.assertRaises(ValueError):summarize(a)
