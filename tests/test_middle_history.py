import unittest
import numpy as np
from harpq.middle_history import spans, decompose


class MiddleHistory(unittest.TestCase):
    def test_high_window_and_kernel_partitions_never_change(self):
        for arm in ("hhh","lhh","hhl","lhl"):
            self.assertEqual(spans(arm),((0,18,arm[0]=="h"),(18,22,True),(22,24,arm[2]=="h")))
        with self.assertRaises(ValueError):spans("lll")

    def test_additive_decomposition_and_future_control(self):
        base=np.full((64,9),2.); early=np.zeros_like(base);early[:,2:]=.15
        late=np.zeros_like(base);late[:,7:]=.4
        rows={"hhh":base,"lhh":base+early,"hhl":base+late,"lhl":base+early+late,"external":base+.1}
        parts=decompose(rows)
        np.testing.assert_allclose(sum(parts.values()),(rows["lhl"]-rows["external"]).mean(1))
        rows["hhl"]=rows["hhl"].copy();rows["hhl"][0,3]+=.01
        with self.assertRaises(ValueError):decompose(rows)
