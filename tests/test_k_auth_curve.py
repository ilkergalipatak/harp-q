import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class AuthCurveTests(unittest.TestCase):
    def test_other_texts_both_histories_both_orders_no_initial_curve_reuse(self):
        from launch_k_wire import replicate_pairs
        seq=list(replicate_pairs(auth_curve=True))
        self.assertEqual(len(seq),16)
        self.assertEqual({v[1] for v in seq},{1,3})
        for row in (1,3):
            for h in ("common","own"):
                orders=[[a for t,r,m,a,g in seq if (r,m,g)==(row,h,2) and t[1]==str(i)] for i in (0,1)]
                self.assertEqual(set(orders[0]),{"packet","q4"})
                self.assertEqual(orders[0][::-1],orders[1])

    def test_short_parent_is_qualified_by_observed_warm_wins_not_its_failed_short_gate(self):
        from launch_k_wire import auth_curve_qualified,SEAL,AUTH_PRIMARY
        proof=dict(primary=AUTH_PRIMARY,fixture=SEAL,summary={"2":dict(passed=False,
                       clock={"passed":True,"gain":.12,"pairs":[.11,.12,.13,.14]})})
        self.assertTrue(auth_curve_qualified(proof))
        for change in (dict(pairs=[.11,.12,0,.14]),dict(gain=.05),dict(passed=False)):
            mod=proof["summary"]["2"]["clock"]|change
            self.assertFalse(auth_curve_qualified(proof|dict(summary={"2":{"clock":mod}})))

    def test_cross_history_frozen_scores_only_compare_until_first_different_input(self):
        from audit_k_curve import common_steps
        self.assertEqual(common_steps([5,7,9,1],[5,7,8,1]),2)
        self.assertEqual(common_steps([5,7],[5,7,8]),2)
        self.assertEqual(common_steps([0],[1]),0)

    def test_report_retains_every_measured_peak_overage_without_changing_times(self):
        from audit_k_curve import budget_result
        records={"p":{"peak":2<<30},"q":{"peak":(2<<30)+244*1024}}
        self.assertEqual(budget_result(records),{"within_all_peaks":False,"over_bytes":{"q":244*1024}})

    def test_untimed_control_requires_exact_generator_not_just_self_consistent_hash(self):
        from audit_k_curve_control import check_build, VERIFIED_LONG
        from harpq.k_requests import WIRE
        from launch_k_wire import LONG_WIRE
        def manifest(h):return [WIRE+"  compat-short",LONG_WIRE+"  compat-long",h+"  verify48"]
        check_build(manifest(VERIFIED_LONG),VERIFIED_LONG,True)
        with self.assertRaises(ValueError):check_build(manifest("fake"),"fake",True)
