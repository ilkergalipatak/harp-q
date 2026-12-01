import unittest
import numpy as np
from harpq.granite_host_admission import route_bills
from harpq.granite_prompt_slots import bill


class ExpertHostTraffic(unittest.TestCase):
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
