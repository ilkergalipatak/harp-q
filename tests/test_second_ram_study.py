import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from second_ram_study import compare


class SecondRamStudyTests(unittest.TestCase):
    def test_residual_credit_cannot_change_h2d_precision_request_count_or_base_quote(self):
        a=dict(counts=dict(ssd_physical=4000000000,ram_hits=7168,requests=33792,weight_h2d=4706592768,
                           gpu_hits=4608),ledger=dict(quotes=[0,1800000000,3600000000,5400000000],
                           combined_charged=4200000000),elapsed_ns=10)
        b=dict(counts={**a['counts'],'ram_hits':8528,'ssd_physical':3654580224},elapsed_ns=9,
               ledger=dict(quotes=[0,1454580224,3254580224,5054580224],combined_charged=3854580224))
        self.assertEqual(compare(a,b,4,2)['saved'],345419776)
        for k in ('weight_h2d','requests','gpu_hits'):
            with self.assertRaises(ValueError):compare(a,{**b,'counts':{**b['counts'],k:1}},4,2)
        with self.assertRaises(ValueError):compare(a,b,2,2)
        with self.assertRaises(ValueError):compare(a,b,4,0)
        with self.assertRaises(ValueError):compare(a,{**b,'ledger':{**b['ledger'],'quotes':[0]*4}},4,1)
