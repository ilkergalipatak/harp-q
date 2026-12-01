from hashlib import sha256
import unittest
import numpy as np
from harpq.anchor_packets import unframe
from harpq.gate_table_wire import sidecar,open_sidecar,make_tail,open_tail
from harpq.integrity import crc32c


class TableWire(unittest.TestCase):
    def test_independent_audit_unpacks_little_endian_pairs(self):
        from harpq.gate_table_wire import audit_pairs
        self.assertEqual(audit_pairs(bytes([0xe4,0x1b])).tolist(),[0,1,2,3,3,2,1,0])

    def test_cold_table_is_one_aligned_authenticated_page(self):
        raw=(np.arange(160,dtype='<f2')/8).astype('<f2').tobytes();pin=sha256(raw).hexdigest()
        page=sidecar(raw);self.assertEqual(len(page),4096)
        self.assertEqual(open_sidecar(page,pin).tobytes(),raw)
        for i in (0,24,75,4000):
            broken=bytearray(page);broken[i]^=1
            with self.assertRaises(ValueError):open_sidecar(bytes(broken),pin)
        with self.assertRaises(ValueError):open_sidecar(page,'1'*64)

    def test_tail_requires_correct_parent_codec_table_and_stage(self):
        p='8'*64;n='model.layers.1.mlp.gate_proj';parent=b'P'*32;body=bytes(128*32)
        z=make_tail(n,0,128,2,parent,body,p,crc32c)
        self.assertEqual(open_tail(z,n,0,128,2,parent,p,crc32c),body)
        with self.assertRaises(ValueError):unframe(z,n,0,128,2,parent)
        for s,h,table in [(2,b'Q'*32,p),(3,parent,p),(2,parent,'2'*64)]:
            with self.assertRaises(ValueError):open_tail(z,n,0,128,s,h,table,crc32c)
        with self.assertRaises(ValueError):make_tail(n,0,128,0,bytes(32),body,p,crc32c)
