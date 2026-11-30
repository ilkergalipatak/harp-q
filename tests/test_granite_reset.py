import unittest
import numpy as np
from harpq.granite_reset import verify_resets


class ResetPolicyTests(unittest.TestCase):
    def test_only_first_two_ranks_once_per_actual_history_on_both_projections(self):
        ordered=np.tile(np.arange(8),(12,24,1))
        applied=np.zeros((2,12,24),dtype=np.uint8)
        applied[:,::6,:]=3
        verify_resets(ordered,applied,2,6)
        # The scored chunk begins at index 2; an existing KV is not a reset.
        applied[:,2::6,:]=3
        with self.assertRaises(ValueError):verify_resets(ordered,applied,2,6)

    def test_second_projection_and_w6_control_cannot_silently_refine(self):
        ids=np.tile(np.arange(8),(7,24,1));a=np.zeros((2,7,24),np.uint8)
        verify_resets(ids,a,1,7,always_w6=True)
        a[0,0,0]=3
        for w6 in (False,True):
            with self.assertRaises(ValueError):verify_resets(ids,a,1,7,always_w6=w6)
