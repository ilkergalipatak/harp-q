import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class GateAuditTests(unittest.TestCase):
    def test_count_input_once_and_both_outputs_and_do_not_charge_pairs_as_singles(self):
        from audit_k_gate import host_ledger
        keys=["blk.0.ffn_"+k+".weight" for k in ("gate","up","down")]
        index={k:{"shape":[8,4]} for k in keys}
        old=[[k,16,32,1,2,3] for k in keys]
        calls=dict(host=old[2:],gate_mode="share",gate_calls=[[keys[:2],16,64,2,5,7]])
        self.assertEqual(host_ledger(calls,old,index,"share"),[2,32,96,3,7,10])
        for bad in (dict(host=old),dict(gate_calls=[]),dict(gate_calls=[[keys[:2],32,64,2,5,7]])):
            with self.assertRaises(ValueError):host_ledger(calls|bad,old,index,"share")

    def test_gate_depends_on_warm_gain_p95_ttft_and_each_pair(self):
        from audit_k_gate import contrast
        ok=dict(first=10,peak=4<<30,gaps=[10]*7)
        good=ok|dict(gaps=[8]*7)
        self.assertTrue(contrast([ok]*4,[good]*4)["passed"])
        for bad in (ok,good|dict(first=15),good|dict(peak=(4<<30)+1)):
            self.assertFalse(contrast([ok]*4,[good,good,good,bad])["passed"])
        self.assertFalse(contrast([ok]*4,[good,good,good,dict(failure="oom-kill")])["passed"])
