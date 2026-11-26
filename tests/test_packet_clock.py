import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from packet_clock import check_pairs,packet_cases,preflight


class PacketClockTests(unittest.TestCase):
    def test_single_weaker_pair_or_eos_without_gap_cannot_win(self):
        def rows():
            return [dict(case=list(c),signature='a',clocks=dict.fromkeys(('first','last','gap'),
                         94 if c[-1]=='canonical' else 100)) for c in packet_cases()]
        runs=rows()
        self.assertTrue(check_pairs(runs)[2]['gap']['passed'])
        r=next(r for r in runs if r['case'][1:]==[2,0,'canonical'])
        r['clocks']['gap']=96
        self.assertFalse(check_pairs(runs)[2]['gap']['passed'])
        r['clocks']['gap']=None
        self.assertFalse(check_pairs(runs)[2]['gap']['passed'])
        r['signature']='different score or transfer'
        with self.assertRaises(ValueError):check_pairs(runs)
        with self.assertRaises(ValueError):check_pairs(rows()[:-1])

    def test_frozen_audit_and_distinct_builds_required(self):
        from packet_clock import PRIOR,PINS
        self.assertIsNone(preflight(PRIOR,PINS,PINS))
        for audit,claimed,actual in [('x',PINS,PINS),(PRIOR,PINS,dict.fromkeys(PINS,PINS['generic'])),
                                      (PRIOR,{},PINS)]:
            with self.assertRaises(ValueError):preflight(audit,claimed,actual)
