from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from harpq.granite_rtn_wire import frame, length
from harpq.granite_stripe_fetch import fetch_suffix, open_index


class StripeWitness(unittest.TestCase):
    def test_selected_offsets_authenticated_missing_and_corrupt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "l00_e00_input"
            path = root / (name + ".3")
            parent = bytes([31]) * 32
            frames = [frame(name, 128*r, 1024, 3, parent, bytes([r])*length(1024,3)) for r in range(8)]
            index = bytearray(2048)
            for r, blob in enumerate(frames):
                index[(4*r+2)*32:(4*r+4)*32] = parent + sha256(blob).digest()
            ix = root / "pins"
            ix.write_bytes(index)
            with self.assertRaises(ValueError):
                open_index(ix, "0"*64)
            pins = open_index(ix, sha256(index).hexdigest())
            def fetch(rows):
                return fetch_suffix(path, 0, rows, pins, direct=False)
            path.write_bytes(b"".join(frames))
            got,reads=fetch([0,2,5,7])
            f=len(frames[0])
            self.assertEqual(reads,[(r*f,f) for r in [0,2,5,7]])
            self.assertEqual({r:b[0] for r,b in got.items()},{0:0,2:2,5:5,7:7})
            path.write_bytes(b"".join(frames[:7]))
            got,reads=fetch([2,7])
            self.assertEqual((list(got),reads),([2],[(2*f,f)]))
            with path.open("ab") as dest: dest.write(b"x")
            with self.assertRaises(ValueError): fetch([7])
            path.write_bytes(frames[0][:-1]+b"x"+b"".join(frames[1:]))
            with self.assertRaises(ValueError): fetch([0])
            path.unlink()
            self.assertEqual(fetch([0]),({},[]))
            with self.assertRaises(ValueError): fetch([3,3])
