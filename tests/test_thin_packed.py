import unittest


class PackedWorkingSetTest(unittest.TestCase):
    def test_cold_reads_are_paid_once_per_cacheable_matrix_and_never_for_unused_names(self):
        from harpq.thin_packed import placement, DemandCache
        sizes={"q":4,"k":2,"down":9,"embed":6}
        # Frozen streaming order, not sorted by any prompt score or timing.
        plan=placement(["q","k","down"],sizes,7)
        self.assertEqual(plan,{"q":4,"k":2})
        calls=[]
        def fetch(n):calls.append(n);return bytearray(sizes[n])
        cache=DemandCache(plan)
        self.assertIs(cache.get("k",fetch),cache.get("k",fetch))
        self.assertEqual(cache.bytes,2)
        cache.get("q",fetch)
        cache.get("down",fetch);cache.get("down",fetch)
        self.assertEqual((calls,cache.bytes),(["k","q","down","down"],6))
        for order,cap in ((["q","q"],9),(["unknown"],2),(["k"],-1)):
            with self.assertRaises(ValueError):placement(order,sizes,cap)

    def test_rejects_wrong_extent_without_retaining_it(self):
        from harpq.thin_packed import DemandCache
        c=DemandCache({"q":4})
        with self.assertRaises(ValueError):c.get("q",lambda n:bytearray(3))
        self.assertEqual(c.bytes,0)
        self.assertEqual(c.get("q",lambda n:bytearray(4)),bytearray(4))

    def test_packed_cold_fill_is_not_subtracted_from_first_forward(self):
        from harpq.thin_step import verify_packed
        h=["1"*64,"2"*64]
        for j in (0,1,5):
            common=2071461888-(1073479680 if j else 0)
            gates=(1596 if j==5 else 1806)<<20
            r=dict(step=j,ns=1,common=[common,73 if j else 160],gates=[gates,448 if j==5 else 672],
                   guest=common+gates,held=(210<<20) if j==5 else 0,reserved=2300<<20,
                   kv_bytes=262144*(16+j),hashes=h,packed_cache=1073479680,entries=87)
            verify_packed(r,j,h)
            with self.assertRaises(ValueError):verify_packed(dict(r,entries=86),j,h)
            with self.assertRaises(ValueError):verify_packed(dict(r,common=[common-4096,73]),j,h)
