import hashlib
import io
import unittest
from harpq.granite_shared import bank_chunks, geometry


class SharedBankTests(unittest.TestCase):
    def test_tied_head_and_all_shared_geometry_without_experts(self):
        entries = list(geometry())
        self.assertEqual(len(dict(entries)), 170)
        self.assertEqual(entries[0], ("model.embed_tokens.weight", (49152, 1024)))
        self.assertEqual(entries[-1], ("model.norm.weight", (1024,)))
        self.assertFalse(any("input_linear" in name or "lm_head" in name for name, _ in entries))

    def test_pins_cover_padding_and_tensors_crossing_a_chunk(self):
        buf=io.BytesIO()
        pins=bank_chunks([b"a"*4090,b"b"*10],buf,4096)
        self.assertEqual(buf.getvalue(),b"a"*4090+b"b"*10+bytes(4092))
        self.assertEqual(pins,[hashlib.sha256(buf.getvalue()[i:i+4096]).digest() for i in (0,4096)])
