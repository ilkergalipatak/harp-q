import unittest
import numpy as np
from harpq.granite_host_admission import route_bills, oracle_hits
from harpq.granite_prompt_slots import bill


class ExpertHostTraffic(unittest.TestCase):
    def test_already_selected_late_experts_survive_early_misses(self):
        freq=np.tile(np.arange(32),(24,1));r=np.tile(np.arange(8,16),(64,24,1))
        r[1]=[16,17,18,19,20,21,14,15]
        a=route_bills(r,freq,1,'lru');b=route_bills(r,freq,1,'protected')
        self.assertLess(b[1,1],a[1,1]);self.assertEqual(a[1,0]-b[1,0],48)
        np.testing.assert_array_equal(a[:,2],b[:,2])

    def test_clairvoyant_byte_floor_matches_exhaustive_cache_actions(self):
        from functools import lru_cache
        from itertools import combinations,product
        for stream in product(range(3),repeat=5):
            for cap in (1,2):
                @lru_cache(None)
                def best(pos,state):
                    if pos==len(stream):return 0
                    x=stream[pos]
                    if x in state:return 1+best(pos+1,state)
                    return max(best(pos+1,s) for s in combinations(sorted((*state,x)),cap))
                expected=max(best(0,s) for s in combinations(range(3),cap))
                self.assertEqual(sum(oracle_hits(stream,cap)),expected)
    def test_equal_memory_lru_can_lose_or_win_with_identical_uploads(self):
        frequency=np.tile(np.arange(32),(24,1))
        # An unchanging scan evicts each eligible LRU prefix before reuse.
        ids=np.tile(np.arange(8),(64,24,1))
        fixed=route_bills(ids,frequency,1,'fixed')
        np.testing.assert_array_equal(fixed,bill(ids,frequency,1,'fixed'))
        lru=route_bills(ids,frequency,1,'lru')
        self.assertGreater(lru[1,1],fixed[1,1]);np.testing.assert_array_equal(fixed[:,2],lru[:,2])
        # Reverse a disjoint hot set; its last two become LRU hits, always paying W8 tails.
        alt=np.tile(np.arange(8,16),(64,24,1));alt[1::2]=alt[1::2,:,::-1].copy()
        old=route_bills(alt,frequency,1,'fixed');new=route_bills(alt,frequency,1,'lru')
        self.assertLess(new[1,1],old[1,1]);self.assertEqual(new[1,0],old[1,0])
