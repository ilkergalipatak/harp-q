import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mixtral_panel_inputs import select_ids


class MixtralPanelTests(unittest.TestCase):
    def test_slices_are_disjoint_fixed_before_routing_and_preserve_source_order(self):
        source=np.arange(8*129,dtype='<i8').reshape(8,129)
        out=select_ids(source)
        self.assertEqual(out.shape,(16,4))
        np.testing.assert_array_equal(out[0],source[0,16:20])
        np.testing.assert_array_equal(out[1],source[0,80:84])
        np.testing.assert_array_equal(out[15],source[7,80:84])
        np.testing.assert_array_equal(out,select_ids(source))
        for bad in (source.astype('f4'),source[:-1],np.zeros_like(source),source+32000):
            with self.assertRaises(ValueError):select_ids(bad)
