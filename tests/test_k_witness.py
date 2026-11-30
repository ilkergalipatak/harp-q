from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harpq.k_anchor import layout, put
from harpq.k_witness import WitnessReader


class WitnessTest(unittest.TestCase):
    def test_all_frame_bytes_rechecked_after_full_acceptance_and_partial_retry(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);name="blk.0.attn_v.weight";rows,cols=128,32768
            parts=[bytes([11+i])*layout(name,"Q4_K",rows,cols,i)[0] for i in range(2)]
            m=put(root,name,"Q4_K",rows,cols,parts)
            with WitnessReader(root,{name:m},direct=False) as rd:
                rd.select({name})
                base=root/(name+".0");tail=root/(name+".1");tail.rename(root/"later")
                self.assertEqual(rd.load(name,2)[0],parts[:1])
                self.assertEqual(rd.stats()["admitted"],1)
                (root/"later").rename(tail)
                self.assertEqual(rd.load(name,2),(parts,sum(m["size"])))
                self.assertEqual(rd.stats()["checked"],1)
                for off in (0, 4100, 2**20+100, m["size"][0]-1):
                    with base.open("r+b") as f:
                        f.seek(off);original=f.read(1);f.seek(off);f.write(bytes([original[0]^37]))
                    with self.assertRaises(ValueError):rd.load(name,2)
                    with base.open("r+b") as f:f.seek(off);f.write(original)
                self.assertEqual(rd.load(name,2)[0],parts)
                base.unlink()
                with self.assertRaises(FileNotFoundError):rd.load(name,2)

    def test_resident_frames_never_get_repeat_state_or_bypass_first_validation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);n="blk.1.attn_k.weight";parts=[bytes(128*w) for w in (80,64)]
            m=put(root,n,"Q4_K",128,256,parts)
            with WitnessReader(root,{n:m},direct=False) as rd:
                rd.select(set())
                for _ in range(2):self.assertEqual(rd.load(n,2)[0],parts)
                self.assertEqual(rd.stats()["digest_bytes"],0)
            with WitnessReader(root,{n:m},direct=False) as rd:
                rd.select({n})
                with (root/(n+".0")).open("r+b") as f:f.seek(4096);f.write(b"Z")
                with self.assertRaises(ValueError):rd.load(n,1)
                self.assertEqual(rd.stats()["admitted"],0)

    def test_identical_reread_cannot_rebind_a_witness_to_another_manifest_or_parent(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);n="blk.0.ffn_up.weight";parts=[bytes(128*w) for w in (80,64)]
            m=put(root,n,"Q4_K",128,256,parts)
            with WitnessReader(root,{n:m},direct=False) as rd:
                rd.select({n});rd.load(n,2)
                raw=memoryview((root/(n+".1")).read_bytes())
                with self.assertRaises(ValueError):rd.verify(n,1,len(parts[1]),raw,bytes(32))
                m["sha"][1]="0"*64
                with self.assertRaises(ValueError):rd.load(n,2)
