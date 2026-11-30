import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class WarmSpanTest(unittest.TestCase):
    def test_representative_requires_each_pair_and_aggregate(self):
        from k_warm_span import representative
        self.assertTrue(representative([100]*4,[92,108,94,106])["passed"])
        for v in ([121,99,98,97],[115]*4):
            self.assertFalse(representative([100]*4,v)["passed"])
        with self.assertRaises(ValueError):representative([100]*3,[99]*3)

    def test_activity_requires_physical_direction_and_bytes(self):
        from k_warm_span import verify_copies
        host=[["a",128,64,4,3,2]]
        # Input id, host result, staged weight, host input, scalar selection; D2D separate.
        def rec(n,k):return [101,103,n,1,k,0,2]
        ops=[rec(8,1),rec(64,1),rec(256,1),rec(128,2),rec(8,2),rec(512,8)]
        self.assertEqual(verify_copies(ops,host,[256])["h2d_bytes"],328)
        with self.assertRaises(ValueError):verify_copies(ops[:-2],host,[256])
        # Aggregate bytes can stay the same but hide a missing real transfer.
        with self.assertRaises(ValueError):verify_copies([rec(72,1),*ops[2:]],host,[256])

    def test_concurrent_device_work_is_not_added_to_host_wall(self):
        from k_warm_span import partition
        r=partition(10,30,[("dot",13,21),("return",21,24)],
                    [("kernel",11,16),("copy",14,18),("copy",18,20)])
        self.assertEqual(r["joint"],{"other/idle":7,"other/kernel":2,"dot/kernel":1,
                         "dot/both":2,"dot/copy":4,"dot/idle":1,"return/idle":3})
        self.assertEqual(sum(r["joint"].values()),20)

    def test_invalid_host_overlap_and_incomplete_timestamps_rejected(self):
        from k_warm_span import partition
        for spans in ([("dot",11,17),("input",15,20)],[("dot",12,12)],[("dot",9,12)]):
            with self.assertRaises(ValueError):partition(10,30,spans,[])
        with self.assertRaises(ValueError):partition(10,30,[],[("kernel",19,17)])
