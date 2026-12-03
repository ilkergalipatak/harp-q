import unittest


class HeadroomScreenTest(unittest.TestCase):
    def test_fixed_start_charge_never_expands_the_memory_budget(self):
        from harpq.headroom_screen import pad_bytes
        target = 1200 << 20
        self.assertEqual(pad_bytes(target - 12345), 12288)
        self.assertEqual(pad_bytes(target - (256 << 20)), 256 << 20)
        self.assertEqual(pad_bytes(target + (8 << 20)), 0)
        for invalid in (True, 0, target - (257 << 20), target + (8 << 20) + 1):
            with self.assertRaises(ValueError):pad_bytes(invalid)
