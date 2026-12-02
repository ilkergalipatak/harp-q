import unittest
from hashlib import sha256
from harpq.v4_history import slice_history


class HistoryTests(unittest.TestCase):
    def test_selects_only_one_complete_history(self):
        raw=bytes(range(128))
        pin=lambda x:sha256(x).hexdigest()
        self.assertEqual(slice_history(raw,2,4,4,pin(raw),pin(raw[64:96])),raw[64:96])
        for row,panel,part in [(4,pin(raw),pin(raw[:32])),(2,'0'*64,pin(raw[64:96])),
                               (2,pin(raw),pin(raw[:32]))]:
            with self.assertRaises(ValueError):slice_history(raw,row,4,4,panel,part)
