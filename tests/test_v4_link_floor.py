import unittest
from harpq.v4_link_floor import link_floor,payload


class Floor(unittest.TestCase):
    def test_cache_and_units_only_bound_bytes_not_time_of_compute(self):
        self.assertEqual(link_floor(64_000_000,32_000_000),dict(bytes=32_000_000,ms=1.))
        self.assertEqual(link_floor(10,20)['ms'],0.)
        with self.assertRaises(ValueError):link_floor(10,-1)

    def test_body_bytes_not_framed_file_bytes(self):
        z=payload(12);self.assertEqual(z['optional'],32*92*34*4096);self.assertEqual(z['parents'],3112288256)
        self.assertEqual(z['optional']-payload(11)['optional'],32*34*4096)
