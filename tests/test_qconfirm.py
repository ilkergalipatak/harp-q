import unittest
import numpy as np
from harpq.qconfirm import freeze_starts, decision, source_intervals


class ConfirmTests(unittest.TestCase):
    def test_cross_source_blocklist_binds_actual_rows_not_just_offsets(self):
        text=np.arange(300,dtype="<i8")
        starts=[0,235];rows=np.stack([text[:65],text[-65:]])
        self.assertEqual(source_intervals(text,starts,rows),[(0,65),(235,300)])
        for wrong in ([-1,235],[0,236],[0,0],[1,235],[True,235],[0]):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):
                source_intervals(text,wrong,rows)
        with self.assertRaises(ValueError): source_intervals(text,starts,rows[::-1])
        with self.assertRaises(ValueError): source_intervals(text,starts,rows.astype("f8"))

    def test_guard_and_duplicate_text_and_quota(self):
        corpus=np.arange(16000,dtype="i8")
        corpus[9000:9500]=corpus[500:1000]
        prior=[corpus[500:1000]]
        s=freeze_starts(corpus,[(1500,1720)],prior,4,3,17)
        self.assertEqual(s,freeze_starts(corpus,[(1500,1720)],prior,4,3,17))
        self.assertEqual([sum(j*4000<=v<(j+1)*4000 for v in s) for j in range(4)],[3]*4)
        self.assertTrue(min(np.diff(s))>=129)
        seen={tuple(prior[0][i:i+12]) for i in range(len(prior[0])-11)}
        for v in s:
            self.assertTrue(v+129<=1500 or v>=1784)
            grams={tuple(corpus[i:i+12]) for i in range(v,v+54)}
            self.assertTrue(seen.isdisjoint(grams));seen.update(grams)

    def test_never_substitute_or_reuse_in_impossible_stratum(self):
        with self.assertRaises(ValueError):freeze_starts(np.zeros(1000,"i8"),[],[],2,2,7)

    def test_external_gate_is_not_the_internal_gate(self):
        x=np.ones(512);scores=dict(micro=x,dynamic472=x,staticmicro=x+.1,external=x-.02)
        self.assertFalse(decision(scores)["pass_all"])
        scores["external"]=x.copy()
        self.assertTrue(decision(scores)["pass_all"])
        scores["micro"]=x[:64]
        with self.assertRaises(ValueError):decision(scores)

    def test_spatial_clustering_can_block_promotion(self):
        micro=np.ones(512)
        clustered=np.repeat(np.tile([-.025,.033],16),16)
        result=decision(dict(micro=micro,external=micro-clustered,staticmicro=micro+.02,dynamic472=micro))
        self.assertTrue(result["pass_primary"])
        self.assertFalse(result["pass_all"])
        self.assertGreater(result["coarse"]["external"]["upper_pct"],1.)
