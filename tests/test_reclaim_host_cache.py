import unittest


class FirstUseHostTest(unittest.TestCase):
    def test_survives_reused_direct_buffer_and_never_admits_unrequested_or_failed_bytes(self):
        from harpq.host_extents import HostExtents
        slab=bytearray(4)
        observed=[]
        def read(name):
            observed.append(name);slab[:]=name.encode()*4
            return memoryview(slab)
        c=HostExtents({"a":4,"c":4})
        self.assertEqual(c.get("a",read),b"aaaa")
        self.assertEqual(c.get("b",read),b"bbbb")
        self.assertEqual(c.get("a",read),b"aaaa")
        self.assertEqual((observed,c.bytes,c.hit_bytes,c.hits),(["a","b"],4,4,1))
        with self.assertRaises(ValueError):c.get("c",lambda n:b"x")
        self.assertEqual(c.bytes,4)
        c.clear()
        self.assertEqual((c.bytes,c.hit_bytes,c.hits),(0,0,0))
        self.assertEqual(c.get("a",read),b"aaaa")
        self.assertEqual(observed,["a","b","a"])

    def test_on_miss_reads_full_extent_and_ram_hits_still_pay_real_h2d(self):
        from harpq.host_extents import validate_host_step
        h=["a"*64,"b"*64]
        for j in range(9):
            cold=j==0;gates=(1596 if j in (4,5,6) else 1806)<<20
            common=[2071461888,160] if cold else [597491712,44]
            v=dict(step=j,ns=1,common=common,gates=[gates,448 if j in (4,5,6) else 672],
                   guest=common[0]+gates,held=(210<<20) if 3<=j<=6 else 0,reserved=2200<<20,
                   kv_bytes=262144*(16+j),hashes=h,packed_cache=1073479680,entries=87,
                   ram_bytes=400490496,ram_entries=29,ram_hits=[0,0] if cold else [400490496,29],
                   projection_h2d=[2071461888,160] if cold else [997982208,73])
            validate_host_step(v,j,h)
            for bad in (dict(v,projection_h2d=[0,0]),dict(v,ram_bytes=0),dict(v,guest=0)):
                with self.assertRaises(ValueError):validate_host_step(bad,j,h)
