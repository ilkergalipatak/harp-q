import unittest
import numpy as np
from harpq.stream_transfer import inputs,contrast

class StreamTransfer(unittest.TestCase):
    def test_only_registered_rows_without_last_target_are_served(self):
        ids=np.arange(64*65).reshape(64,65).astype('i8')
        for row in (0,32):np.testing.assert_array_equal(inputs(ids,row),ids[row,:64])
        for row in (1,False,33):
            with self.assertRaises(ValueError):inputs(ids,row)

    def test_matching_means_cannot_hide_individual_divergence(self):
        ref=np.ones((2,2,64));v=ref.copy();v[0,1,16]+=.2;v[1,1,16]-=.2
        self.assertFalse(contrast(v,ref)['passed'])
        v=ref.copy();v[:,1,16:]+=.004
        self.assertFalse(contrast(v,ref)['passed'])
        self.assertTrue(contrast(ref,ref)['passed'])
