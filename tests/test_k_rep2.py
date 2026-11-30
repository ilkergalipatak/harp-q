import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class ReplicateTest(unittest.TestCase):
    def test_two_other_rows_both_histories_reversed_within_each_matched_cell(self):
        from launch_k_wire import replicate_pairs
        seq=list(replicate_pairs())
        self.assertEqual(len({v[0] for v in seq}),16)
        self.assertEqual({v[4] for v in seq},{2})
        for row in (0,2):
            for history in ("own","common"):
                arms=[v[3] for v in seq if v[1:3]==(row,history)]
                self.assertEqual(set(arms[:2]),{"packet","q4"})
                self.assertEqual(arms[:2],arms[2:][::-1])

    def test_decode_win_cannot_override_ttft_or_wrong_scores(self):
        from audit_k_rep2 import compare
        def case(t,first=1,ok=True):return dict(gaps=[t]*7,first=first,peak=2<<30,ok=ok)
        ref=[case(100) for _ in range(8)];candidate=[case(80) for _ in range(8)]
        self.assertTrue(compare(ref,candidate)["passed"])
        candidate[2]=case(80,2)
        self.assertTrue(compare(ref,candidate)["warm_pass"]);self.assertFalse(compare(ref,candidate)["passed"])
        candidate[2]=case(80,ok=False)
        self.assertFalse(compare(ref,candidate)["passed"])
