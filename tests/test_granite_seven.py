import unittest
from harpq.granite_seven import pair_view, jobs


class SevenPairs(unittest.TestCase):
    def test_both_oracle_waves_skip_warmups_and_pilot(self):
        panel=list(range(16))
        self.assertEqual(pair_view(panel,1),([2,3],0,4))
        self.assertEqual(pair_view(panel,4),([8,9],1,2))
        self.assertEqual(pair_view(panel,7),([14,15],1,8))
        for bad in (0,8,True):
            with self.assertRaises(ValueError):pair_view(panel,bad)

    def test_no_qualification_in_clock_and_matched_orders_for_every_pair(self):
        q=list(jobs(False));c=list(jobs(True))
        self.assertEqual(len(q),14);self.assertEqual(len(set(c)),56)
        self.assertTrue(all(i is None and arm=="paired" for _,_,i,arm,_ in q))
        for h in range(1,8):
            for b in ("tight","wide"):
                self.assertEqual({(a,r) for n,cap,_,a,r in c if (n,cap)==(h,b)},
                                 {(a,r) for a in ("serial","paired") for r in (False,True)})
