import unittest
from harpq.k_verify_clock import partition


class VerifyClock(unittest.TestCase):
    def test_nested_times_count_each_nanosecond_once(self):
        # Authentication includes CRC, both SHA operations, body copy and metadata.
        got = partition(100, dict(read=15,auth=35,crc=4,header=19,frame=8,
                                  host=5,h2d=12,project=20))
        self.assertEqual(list(got.values()),[15,4,15,8,8,5,12,20,13])

    def test_impossible_nested_or_total_clocks_are_rejected(self):
        z = dict(read=0,auth=0,crc=0,header=0,frame=0,host=0,h2d=0,project=0)
        for bad in [dict(auth=2,frame=3),dict(crc=1),dict(h2d=21),dict(host=-1)]:
            with self.assertRaises(ValueError): partition(20,{**z,**bad})
