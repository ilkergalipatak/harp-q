import hashlib
import unittest
from harpq.physical_gate_index import make_index, parse_index


class PhysicalIndex(unittest.TestCase):
    def test_offsets_restart_per_file_and_reserved_bytes_are_canonical(self):
        h=hashlib.sha256(b"test").digest()
        rows=[(0,0,0,4096,h),(0,1,0,8192,h),(1,0,4096,4096,h)]
        blob=make_index(rows)
        self.assertEqual(parse_index(blob,{0:8192,1:8192}),{(k,s):(o,n,d) for k,s,o,n,d in rows})
        for i in (16,64+5,-1):
            bad=bytearray(blob);bad[i]=1
            with self.assertRaises(ValueError):parse_index(bad,{0:8192,1:8192})
        for bad in (rows+[rows[0]],[(0,0,4096,4096,h)],[(0,0,0,17,h)]):
            with self.assertRaises(ValueError):parse_index(make_index(bad),{0:8192,1:8192})
