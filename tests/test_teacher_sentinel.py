import unittest
from harpq.micro_teacher import SENTINELS, panel_row, sentinel_jobs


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
