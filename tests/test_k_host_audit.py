import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_k_host import score_delta, check_call


class HostAuditTest(unittest.TestCase):
    def test_do_not_compare_logits_after_histories_diverge(self):
        ref=np.zeros((3,2),"f")
        got=np.array([[0,0],[0,.01],[90,0]],"f")
        s=score_delta(got,ref,[1,2,3],[1,2,2])
        self.assertEqual((s["rows"],s["outside"]), (2,1))
        self.assertAlmostEqual(s["max_abs"],.01)

    def test_reject_weight_bytes_reported_as_output_activation(self):
        check_call(["x",1024,512,1,2,3],"x",[128,256])
        with self.assertRaises(ValueError):
            check_call(["x",1024,32768,1,2,3],"x",[128,256])
