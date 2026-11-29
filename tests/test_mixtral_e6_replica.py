import unittest
import numpy as np
from harpq.mixtral_e6_holdout import select_windows
from harpq.mixtral_e6_replica import expected_reads,paired_p95


class ReplicaTests(unittest.TestCase):
    def test_second_panel_excludes_first_and_old_ranges(self):
        corpus=np.arange(24000,dtype='i8'); old=[(500,65),(10111,62)]
        first,_=select_windows(corpus,old,4)
        excluded=old+[(s,38) for s in first]
        s,rows=select_windows(corpus,excluded,4,seed=620295)
        np.testing.assert_array_equal(rows,select_windows(corpus,excluded,4,seed=620295)[1])
        for start in s:
            self.assertTrue(all(start+38+64<=t or t+n+64<=start for t,n in excluded))
            excluded.append((start,38))

    def test_reads_grouped_unique_and_recurring(self):
        groups=[[[6,3],[3,6]],[[6,3]],[[0,2]],[[2,0]]]
        b=47841280
        self.assertEqual(expected_reads(groups,'fixed'),[57344000+5*b,2*b,4*b,0])
        self.assertEqual(expected_reads(groups,'swap'),[57344000+5*b,b,4*b,0])

    def test_tail_is_a_quantile_not_a_mean(self):
        x=np.full((2,24,32),10000000); y=x.copy(); y[:,:,:4]=20000000
        s=paired_p95(x,y)
        self.assertEqual(s['paired_ci_ms'],[10.,10.])
        self.assertFalse(s['lower'])
