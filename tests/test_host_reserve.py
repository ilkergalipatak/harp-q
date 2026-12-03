import unittest


class HostReserveTest(unittest.TestCase):
    def test_only_proven_common_residency_can_offset_reserve(self):
        from harpq.host_reserve import bounds
        v=bounds(900,50,1024,128,128,32)
        self.assertEqual(v,(False,True))
        self.assertEqual(bounds(900,101,1024,128,128,32),(False,False))
        self.assertEqual(bounds(850,10,1024,128,0,32),(True,True))
        for bad in (-1,129):
            with self.assertRaises(ValueError):bounds(900,50,1024,128,bad,32)

    def test_independent_witness_rejects_misaligned_slots_or_forged_keep(self):
        from harpq.reserve_replay import summarize
        slots = [2621440,1114112]*2
        row = ['test',4096,1500000000,48168960,slots,False,True]
        trace = [['test',4096,1500000000,False]]
        expected = summarize([row],trace,1472<<20)
        self.assertEqual((expected['different'],expected['kept']),(1,0))
        for i,bad in ((4,[1,0,0,0]),(4,[2621440]*4),(6,False),(5,0)):
            corrupt = row.copy();corrupt[i]=bad
            with self.assertRaises(ValueError):summarize([corrupt],trace,1472<<20)
        with self.assertRaises(ValueError):summarize([row],[],1472<<20)
