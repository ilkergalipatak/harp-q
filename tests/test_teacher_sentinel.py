import unittest
from harpq.micro_teacher import SENTINELS, panel_row, sentinel_jobs, sentinel_summary


class SentinelTests(unittest.TestCase):
    def test_quartile_midpoints_are_matched_and_paired_in_both_sources(self):
        self.assertEqual(SENTINELS,(64,192,320,448))
        jobs=sentinel_jobs()
        self.assertEqual(len(jobs),16)
        for j in range(0,len(jobs),2):
            (k,row,d),(k2,row2,p)=jobs[j:j+2]
            self.assertEqual((k,row),(k2,row2))
            self.assertEqual((d,p),('dense','physical'))
        self.assertEqual({(k,row) for k,row,_ in jobs},{(k,r) for k in ('wiki','play') for r in SENTINELS})

    def test_unregistered_row_is_rejected_before_opening_panel(self):
        for row in (1,512,False,-1):
            with self.assertRaises(ValueError):panel_row(None,'wiki',row)

    def test_no_partial_source_decision_or_token_as_independent_window(self):
        import math
        rows={i:dict(physical_nll=2.+v,archived_harp_nll=2.,external_nll=2.,
                     strict=(j!=0)) for j,(i,v) in enumerate(zip(SENTINELS,[.01,-.02,0.,.05]))}
        s=sentinel_summary(rows)
        self.assertEqual((s['windows'],s['targets'],s['strict_rows'],s['archive_matched_rows']),(4,256,3,1))
        self.assertAlmostEqual(s['ppl_pct_vs_external'],100*math.expm1(.01))
        rows.pop(64)
        with self.assertRaises(ValueError):sentinel_summary(rows)
