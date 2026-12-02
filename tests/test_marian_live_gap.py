import unittest
from harpq.marian_band_cache import FILE,RAM,GPU


class MarianLiveGap(unittest.TestCase):
    def test_deferred_band_neither_fetches_nor_warms_lru(self):
        from harpq.marian_live_gap import tiers
        self.assertEqual(tiers([1,2,1,3,1,2],[0,0,0,1,0,0]),[FILE,FILE,GPU,-1,GPU,GPU])
        self.assertEqual(tiers([1,2,1,3,1,2],[0]*6),[FILE,FILE,GPU,FILE,GPU,RAM])

    def test_partial_rejoin_compares_each_of_six_layers(self):
        from harpq.marian_live_gap import changed_layers
        a=["a"]*6;b=a.copy();b[1]="b";b[4]="b"
        self.assertEqual(changed_layers(a,b),[1,4])
        with self.assertRaises(ValueError):changed_layers(a,b[:-1])

    def test_replay_only_two_consumed_positions_before_emitting_the_next(self):
        from harpq.marian_live_gap import schedule
        self.assertEqual(list(schedule(6,True)),[(0,False),(1,False),(2,False),(3,False),
                                                 (2,True),(3,True),(4,False),(5,False)])
        self.assertEqual(list(schedule(4,True)),list(schedule(4,False)))
