import unittest
from harpq.anchor_exact import check_entries


class AnchorExact(unittest.TestCase):
    def test_overbudget_or_noncanonical_catalog_fails_before_pack_io(self):
        rows=[[[k*4096,4096,'0'*64],[k*4096,4096,'1'*64]] for k in range(64)]
        self.assertEqual(check_entries(rows,12288,12_288+128*4096),(262144,262144))
        with self.assertRaises(ValueError):check_entries(rows,12288,12_287+128*4096)
        rows[1][0][0]=0
        with self.assertRaises(ValueError):check_entries(rows,12288,30<<20)
