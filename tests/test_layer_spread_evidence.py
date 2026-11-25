import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_layer_spread import expected,verify_step


class SpreadProofTests(unittest.TestCase):
    def test_frozen_costs_and_independent_sets_across_tiers(self):
        cold=expected(2,True)
        self.assertEqual(cold,(list(range(0,32,4)),3795845120))
        self.assertEqual(expected(4,True),cold)
        chosen,base=expected(2,False)
        self.assertEqual(len(chosen),23)
        self.assertTrue(set(cold[0])<set(chosen))
        self.assertEqual(base,2906316800)
        self.assertEqual(expected(4,False),(list(range(32)),1897922560))

    def test_rejects_wrong_ids_and_overspend_even_at_matching_bit_count(self):
        ids=[1,415,7212,349]
        base=3795845120;unit=59310080;charge=base+8*unit;rows=81920
        quotes=[base+(i-1)*32*unit for i in range(4)]
        ledger=dict(prefix=None,w6_layers=list(range(0,32,4)),layer_stage_bytes=unit,packet_quote=charge,
            quotes=quotes,charged=charge,completed=charge,combined_charged=charge+rows,
            combined_quotes=[q+rows for q in quotes],row_io=dict(quoted=rows,charged=rows,returned=rows),
            columns=4,phase='prompt',members=[0],fallback_projections=0)
        verify_step(2,True,ids,ledger)
        for bad in [dict(w6_layers=list(range(8))),dict(combined_charged=charge),dict(fallback_projections=1),
                    dict(packet_quote=charge+1),dict(prefix=3)]:
            with self.assertRaises(ValueError):verify_step(2,True,ids,ledger|bad)
