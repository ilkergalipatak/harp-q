import unittest
import numpy as np
from harpq.granite_digest_work import byte_work
from harpq.granite_rtn_wire import frame_size,length


class DigestWorkTests(unittest.TestCase):
    def test_full_prefix_suffix_and_cache_hit(self):
        n=lambda s:8*frame_size(1024,s)
        rows=np.array([[0,5,0,4,4,sum(map(n,range(4))),0,0],
                       [0,5,0,4,4,n(3),0,2],[0,5,0,3,3,0,0,1]])
        result=byte_work(rows)
        self.assertEqual(result['terminal_sha_bytes'],2*n(3))
        self.assertEqual(result['terminal_calls'],16)
        self.assertEqual(result['all_stage_sha_bytes'],2*rows[:,5].sum()+
                         8*sum(length(1024,s) for s in (0,1,2,3,3)))
        rows[1,5]-=4096
        with self.assertRaises(ValueError):byte_work(rows)
