import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_k_host import score_delta, check_call, check_head, common_nll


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

    def test_head_receipt_rejects_extra_decode_expansion_or_prefill_promotion(self):
        check_head({"head":[3,32000,0]},True,3)
        check_head({},False,1)
        for step,enabled,i in (({"head":[3,64000,0]},True,3),({"head":[1,0,0]},True,0),
                               ({"head":[3,32000,1]},True,3),({},True,1),({"head":[1,32000,0]},False,1)):
            with self.assertRaises(ValueError):check_head(step,enabled,i)

    def test_score_only_fixed_history_against_real_next_tokens(self):
        y=np.zeros((2,32000),"f"); gold=np.array([9,7],dtype="i8")
        self.assertIsNone(common_nll("own",y,gold))
        self.assertAlmostEqual(common_nll("common",y,gold),np.log(32000))
