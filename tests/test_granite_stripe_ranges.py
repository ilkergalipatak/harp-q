from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from harpq.granite_rtn_wire import frame,length
from harpq.granite_stripe_ranges import fetch


class RangeReceipt(unittest.TestCase):
    def test_read_only_required_contiguous_runs_and_bind_source(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"l00_e23_output.3"
            frames=[frame("l00_e23_output",128*r,512,3,b"p"*32,bytes([r])*length(512,3)) for r in range(8)]
            p.write_bytes(b"".join(frames));f=len(frames[0])
            pins=[sha256(b).digest() for b in frames]
            parts,io=fetch(p,512,3,[0,1,4,7],pins,direct=False)
            self.assertEqual(io,[(0,2*f),(4*f,f),(7*f,f)])
            self.assertEqual([p[0] for p in parts.values()],[0,1,4,7])
            self.assertEqual(fetch(p,512,3,[],pins,direct=False),({},[]))
            pins[4]=pins[5]
            with self.assertRaises(ValueError):fetch(p,512,3,[4],pins,direct=False)
