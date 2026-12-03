import unittest
from harpq.exchange_addresses import compare_reads, device_totals


class AddressesTest(unittest.TestCase):
    def test_guard_needs_independently_measured_quiet_margins(self):
        from harpq.exchange_addresses import guarded_window
        self.assertEqual(guarded_window([0,10,22,42,53,65],10),(10,53))
        for index in (0,1,3,5):
            bad=[0,10,22,42,53,65];bad[index]=[2,13,None,45,None,60][index]
            with self.assertRaises(ValueError):guarded_window(bad,10)
        # An event straddling an actual guard edge still fails: never clip.
        with self.assertRaises(ValueError):device_totals([(10,53)],["9\t11\t0\temit"])

    def test_equal_byte_or_equal_count_is_not_equal_identity(self):
        stay=("tail",4096,4096);give=[("common",16384,8192)]
        take=[("coupled",0,4096),("coupled",4096,4096)]
        a=[stay,*take];b=[*give,stay]
        compare_reads(a,b,give,take)
        for bad in ([stay,("common",8192,8192)],b+[stay],b+[("tail",0,4096)]):
            with self.assertRaises(ValueError):compare_reads(a,bad,give,take)
        compare_reads(a,list(reversed(a)),[],[])
        with self.assertRaises(ValueError):compare_reads(a,b,[],[])

    def test_copy_bytes_only_inside_synchronized_windows_and_no_crossings(self):
        windows=[(5,10),(20,30)]
        rows=["1\t4\t20\th2d","6\t8\t10\th2d","7\t9\t0\temit","21\t29\t12\th2d"]
        self.assertEqual(device_totals(windows,rows),[10,12])
        for bad in ["3\t6\t3\th2d","9\t12\t3\th2d","19\t22\t3\tcompute"]:
            with self.assertRaises(ValueError):device_totals(windows,[bad])
