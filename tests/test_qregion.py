import unittest
import numpy as np
from harpq.qregion import RegionState, RegionCache


class RegionTests(unittest.TestCase):
    def test_demand_picks_first_token_band_and_never_loads_absent_region(self):
        s=RegionState("demand",2,total=8,width=2,stripe=2)
        ids=np.array([1,6,7]);p=s.plan(ids)
        self.assertEqual((p.band,p.spans),(3,[(0,1),(3,4)]))
        s.commit(p)
        p=s.plan(np.array([2,6,7]))
        self.assertEqual((p.band,p.spans,p.hits),(3,[(1,2)],2))
        s.commit(p);self.assertEqual(int(s.resident.sum()),1)
        s.reset();self.assertFalse(s.resident.any())

    def test_comparator_sequentially_omits_same_retained_band(self):
        s=RegionState("seqcache",4,total=12,width=2,stripe=2)
        ids=np.array([2,3,4])
        p=s.plan(ids);self.assertEqual(p.band,1)
        self.assertEqual(p.spans,[(0,2),(2,4),(4,6)])
        s.commit(p);p=s.plan(ids)
        self.assertEqual(p.spans,[(0,1),(3,5),(5,6)])
        self.assertEqual(p.hits,3)
        with self.assertRaises(ValueError):s.plan(np.array([3,3]))

    def test_unrequested_bytes_of_a_cached_region_are_checked_on_first_use(self):
        s=RegionState("demand",2,total=6,width=2,stripe=2)
        data=np.repeat(np.arange(6,dtype="u1")[:,None],4096,1)
        data[1]=99
        def reader(offset,buf):buf[:]=memoryview(data).cast("B")[offset:offset+len(buf)];return len(buf)
        def verify(i,body):
            if body!=bytes([i])*4096:raise ValueError("bad page")
        with RegionCache(s,reader,verify) as c:
            out=np.zeros((1,4096),"u1");c.fetch(np.array([0]),out)
            self.assertFalse(out.any())
            with self.assertRaisesRegex(ValueError,"bad page"):c.fetch(np.array([1]),out)
            self.assertFalse(s.resident.any())
