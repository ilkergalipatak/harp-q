import unittest
from hashlib import sha256


class RopeWindowTest(unittest.TestCase):
    def test_lookup_only_accepts_a_contiguous_in_range_real_position_sequence(self):
        from harpq.rope_window import window
        self.assertEqual(window([254,255]),slice(254,256))
        self.assertEqual(window([0]),slice(0,1))
        for v in ([],[255,256],[1,3],[1,1],[-1],[True],[1.0],[2,1]):
            self.assertIsNone(window(v))

    def test_table_is_length_and_digest_bound(self):
        from harpq.rope_window import validate_table
        data=bytes(2*256*128*4);pin=sha256(data).hexdigest()
        self.assertIsNone(validate_table(data,pin))
        for bad in (data[:-1],b'x'+data[1:]):
            with self.assertRaises(ValueError):validate_table(bad,pin)

    def test_one_pressured_or_non_improving_table_scope_vetoes_both(self):
        from harpq.rope_resource_gate import qualifies
        ref=[(150,20),(150,20)]
        self.assertTrue(qualifies(ref,[(145,0),(146,0)]))
        for bad in ([(145,1),(146,0)],[(150,0),(146,0)]):
            self.assertFalse(qualifies(ref,bad))
        with self.assertRaises(ValueError):qualifies(ref[:1],[(140,0)])
