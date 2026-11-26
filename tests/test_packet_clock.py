import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from packet_clock import check_pairs,packet_cases,preflight


class PacketClockTests(unittest.TestCase):
    def test_three_sources_debit_the_same_cap_and_repeated_last_row_is_short(self):
        from audit_packet_clock import check_step,CAP,HEAD,UNIT
        ids=[31999,31999];rows=20480;returned=16488
        base=64*UNIT;n=(CAP-base-rows-HEAD)//UNIT
        order=sorted(range(32),key=lambda i:f'{i:05b}'[::-1])
        quotes=[base+(j-1)*32*UNIT for j in range(4)]
        packet=base+n*UNIT
        s=dict(phase='prompt',members=[0],columns=2,quotes=quotes,combined_quotes=[q+rows+HEAD for q in quotes],
               w6_layers=sorted(order[:n]),prefix=None,layer_stage_bytes=UNIT,packet_quote=packet,charged=packet,
               completed=packet,fallback_projections=0,row_io=dict(quoted=rows,charged=rows,returned=returned),
               head_io=dict(quoted=HEAD,charged=HEAD,returned=HEAD,verified_slabs=250),combined_charged=packet+rows+HEAD)
        self.assertEqual(check_step(s,ids,'prompt'),packet+rows+HEAD)
        for bad in (dict(combined_charged=packet+rows),dict(head_io={}),dict(prefix=3),
                    dict(w6_layers=[0]),dict(row_io=dict(quoted=rows,charged=rows,returned=rows)),
                    dict(completed=packet-4096),dict(fallback_projections=1)):
            with self.assertRaises(ValueError):check_step({**s,**bad},ids,'prompt')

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
