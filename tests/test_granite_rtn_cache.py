import tempfile
import unittest
from pathlib import Path
import numpy as np
from harpq import granite_rtn_wire as wire
from harpq.granite_progressive import write_matrix
from harpq.granite_rtn_cache import PrefixSlots


class ResidentTests(unittest.TestCase):
    def fixture(self,root):
        w=np.sin(np.arange(128*128,dtype="f4")).reshape(128,128)
        m={n:write_matrix(root,n,w,encoder=wire.bodies,framer=wire.frame) for n in ("a","b","c")}
        r=wire.Reader(root,m,direct=False)
        return r,np.empty(r.max_payload,"u1")

    def test_cold_full_admission_then_exact_suffix_and_disjoint_uploads(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);r,buf=self.fixture(root)
            slots=PrefixSlots(r,{"a":"gpu","b":"ram"},lambda x:x.copy(),lambda x:x.copy(),np.concatenate)
            for name,src in (("a","gpu"),("b","ram"),("c","disk")):
                truth,rec=slots.get(name,4,buf)
                prefix=sum(wire.length(128,s) for s in range(3));extra=wire.length(128,3)
                self.assertEqual(rec,(4,"disk",sum(r.index[name]["size"]),prefix+extra))
                if src=="disk":continue
                # A retained hit must not reopen ANY lower stage.
                for k in range(3):(root/f"{name}.{k}").unlink()
                z,row=slots.get(name,4,buf)
                np.testing.assert_array_equal(z,truth)
                self.assertEqual(row,(4,src,wire.frame_size(128,3),extra+(prefix if src=="ram" else 0)))
                (root/f"{name}.3").unlink()
                z,row=slots.get(name,4,buf)
                np.testing.assert_array_equal(z,truth[:prefix])
                self.assertEqual(row,(3,src,0,prefix if src=="ram" else 0))
            self.assertEqual(slots.sizes(),(prefix,prefix))
            slots.clear();self.assertEqual(slots.sizes(),(0,0))
            with self.assertRaises(FileNotFoundError):slots.get("a",4,buf)

    def test_corrupt_visible_suffix_fails_and_partial_prefix_is_never_admitted(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);r,buf=self.fixture(root)
            slots=PrefixSlots(r,{"a":"ram","b":"gpu"},lambda x:x.copy(),lambda x:x.copy(),np.concatenate)
            slots.get("a",3,buf)
            with (root/"a.3").open("r+b") as f:f.write(b"bad")
            with self.assertRaises(ValueError):slots.get("a",4,buf)
            (root/"b.2").unlink()
            self.assertEqual(slots.get("b",4,buf)[1][0],2)
            self.assertEqual(slots.sizes()[0],0)
