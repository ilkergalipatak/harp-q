import unittest
import numpy as np

from harpq.quantization import unpack_2bit
from harpq.resident_w4 import fixture


class MatchedW4Tests(unittest.TestCase):
    def test_exact_common_weights_and_nonzero_affine_correction(self):
        rows,cols=256,384
        f=fixture(rows,cols)
        restored=np.zeros((rows,cols),dtype=np.float32)
        for stage in (0,1):
            codes=unpack_2bit(f[f'c{stage}'],rows*cols).reshape(rows,cols)
            self.assertEqual(set(np.unique(codes)),{-2,-1,0,1})
            scales=f[f's{stage}'].reshape(rows//128,cols//128,128).transpose(0,2,1).reshape(rows,-1)
            restored+=codes*scales.astype('f4').repeat(128,axis=1)
        b=restored.reshape(-1,32)
        d=-b.min(1)[:,None]/8
        q=(b/d).round()
        np.testing.assert_array_equal(q*d,b)
        np.testing.assert_array_equal(q.min(1),-8);np.testing.assert_array_equal(q.max(1),7)
        np.testing.assert_array_equal((b.max(1)-b.min(1))/15,d[:,0])
        x=f['x'].reshape(-1,32)
        np.testing.assert_array_equal(abs(x).max(1),127/128)
        self.assertTrue(np.all(x.sum(1)!=0))
        np.testing.assert_array_equal(x*128,(x*128).round())
        np.testing.assert_array_equal(f['y'],(restored.astype('f8')@f['x']).astype('f4'))
        self.assertGreater(len(np.unique(f['y'])),rows//2)
