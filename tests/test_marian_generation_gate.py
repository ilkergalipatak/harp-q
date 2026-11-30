import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_marian_wmt_generate import score_witness
from harpq.wmt_chrf import stats


class MarianGateTests(unittest.TestCase):
    def test_nll_advantage_cannot_override_translation_tie(self):
        arms=("fp32","w4","full","static","dynamic","stream")
        w={"docs":["a","b"],"target_counts":[1,1],"counts":{k:{} for k in arms},
           "stats":{k:[stats("abc","abd")]*2 for k in arms},
           "loss_sums":{"static":[1.1,1.1],"fp32":[.95,.95],"stream":[1.,1.]},
           "parity":{},"io":{},"pins":[]}
        t={"dynamic_vs":{"fp32":{"upper95_ppl_ratio":1.05},"static":{"upper95_nll":-.05}}}
        report=score_witness(w,t)
        self.assertEqual(report["gates"],{k:dict(fp32_noninferiority=False,static_superiority=False)
                                          for k in ("dynamic","stream")})
