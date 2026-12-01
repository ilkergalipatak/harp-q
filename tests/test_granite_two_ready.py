import unittest
import numpy as np
from harpq.granite_two_ready import duplicate_bytes


class RoutedSharing(unittest.TestCase):
    def test_only_shared_physically_requested_stages_count(self):
        # same 8 experts, but only one shared top-two; second request holds W6 in GPU
        ids=np.array([[[[0,1,2,3,4,5,6,7]]],[[[0,2,1,3,4,5,6,7]]]])
        tier=np.zeros_like(ids);tier[1]=1
        got=duplicate_bytes(ids,tier,[100,80],[40,30])
        self.assertEqual(got,dict(sites=1,shared=8,shared_top2=1,duplicate=[40,30],serial=[960,760]))
        tier[1]=2
        self.assertEqual(duplicate_bytes(ids,tier,[100,80],[40,30])['duplicate'],[40,670])
        ids[1]=ids[0]+8
        self.assertEqual(duplicate_bytes(ids,tier,[100,80],[40,30])['duplicate'],[0,0])
