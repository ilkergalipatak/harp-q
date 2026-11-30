import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_k_cold import paired
from launch_k_host import cold_design,expand_design,validate_oom


class ColdGateTests(unittest.TestCase):
    def test_external_expansion_requires_both_budgets_and_same_kernel(self):
        from launch_k_wire import expand_qualified
        report=dict(expand_kernel="abc",cases={str(i):{} for i in range(16)},
                    summary={g:{"contrasts":{"base:expand":{"passed":True}}} for g in ("2","4")})
        self.assertTrue(expand_qualified(report,"abc"))
        self.assertFalse(expand_qualified(report,"other"))
        report["summary"]["4"]["contrasts"]["base:expand"]["passed"]=False
        self.assertFalse(expand_qualified(report,"abc"))

    def test_each_expansion_pair_has_a_reversed_repeat(self):
        trials=list(expand_design())
        self.assertEqual(len(trials),16)
        for g in (2,4):
            for r in (1,3):
                selected=[tag.rsplit("-",1)[1] for tag,row,_,_,ram,_ in trials if row==r and ram==g]
                self.assertEqual(set(selected[:2]),{"base","expand"})
                self.assertEqual(selected[2:],selected[1::-1])
        self.assertEqual(len(list(cold_design(False))),32)

    def test_failure_must_be_certified_for_this_request_and_scope(self):
        tag="c0-g2-r1-own-both";unit="run-abc.scope"
        rec=dict(unit=unit,rc=-15,journal=[
            f"Started {unit} - [systemd-run] /usr/bin/bwrap /study/out/{tag}/stream --gib 2 --cold both.",
            f"{unit}: Failed with result 'oom-kill'."])
        validate_oom(rec,tag,2)
        for bad in (dict(rc=0),dict(unit="other.scope"),dict(journal=rec["journal"][:1])):
            with self.assertRaises(ValueError):validate_oom(rec|bad,tag,2)
        with self.assertRaises(ValueError):validate_oom(rec,tag.replace("own","common"),2)

    def test_any_oom_disqualifies_entire_contrast_without_imputed_times(self):
        ok=dict(first=1,gaps=[1]*7,peak=5)
        v=paired([ok]*4,[ok,ok,ok,{"failure":"oom-kill"}],100)
        self.assertFalse(v["passed"]);self.assertEqual(v["complete_pairs"],3)
        self.assertIsNone(v["gain"])

    def test_one_slower_pair_or_warm_regression_or_excess_memory_blocks_gate(self):
        def trial(first,gap=1,peak=100):return dict(first=first,gaps=[gap]*7,peak=peak)
        a=[trial(10) for _ in range(4)];b=[trial(8) for _ in range(4)]
        self.assertTrue(paired(a,b,100)["passed"])
        for bad in (trial(10),trial(8,2),trial(8,peak=101)):
            self.assertFalse(paired(a,[*b[:3],bad],100)["passed"])
