import unittest
from harpq.rank_overlap_clock import tickets,decision,validate_mode

class RankOverlapClock(unittest.TestCase):
    def test_opt_in_accepts_only_bounded_queue_paths(self):
        validate_mode(False,['decode-full'],False)
        for arm in ('decode-queue','dev-ordinary','dev-learned','free-learned'):validate_mode(True,[arm],False)
        for arms,clock in [(['decode-full'],False),(['decode-serial'],False),(['decode-queue'],True),([],False)]:
            with self.assertRaises(ValueError):validate_mode(True,arms,clock)
    def test_good_mean_is_not_enough_in_one_bad_p95_order(self):
        def block(mean,p95):
            return dict(early=dict(mean=mean,p95=p95),queue=dict(mean=100,p95=100),full=dict(mean=80,p95=80))
        self.assertFalse(decision([block(88,90),block(91,96),block(92,94)])['advance'])
        self.assertTrue(decision([block(89,94),block(90,94),block(90,94)])['advance'])
    def test_sequential_layers_expose_only_actual_ready_observations(self):
        rows=[[i,i*100,i*100+1,i*100+30,i%2==0,i*100+35] for i in range(32)]
        self.assertEqual(tickets(rows,0,3200),(16,32*29,32*5))
        rows[1][2]=rows[1][3]+1
        with self.assertRaises(ValueError):tickets(rows,0,3200)
