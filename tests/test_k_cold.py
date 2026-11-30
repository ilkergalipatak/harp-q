from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harpq.k_anchor import HDR,layout,put
from harpq.k_cold import ConcurrentReader,ProfileReader


class ColdAuthTests(unittest.TestCase):
    def test_fresh_checks_even_if_a_resigned_frame_hash_matches_wrong_payload_header(self):
        n="blk.0.attn_v.weight";parts=[bytes([i+12])*layout(n,"Q6_K",128,256,i)[0] for i in range(3)]
        with TemporaryDirectory() as tmp:
            root=Path(tmp);meta=put(root,n,"Q6_K",128,256,parts);path=root/(n+".1");good=path.read_bytes()
            for cls in (ProfileReader,ConcurrentReader):
                offsets=[0,HDR.size-69,HDR.size-37,HDR.size-4,212,4096]
                for off in offsets:
                    bad=bytearray(good);bad[off]^=31;path.write_bytes(bad)
                    m={**meta,"sha":[*meta["sha"]]};m["sha"][1]=sha256(bad).hexdigest()
                    with cls(root,{n:m},direct=False) as reader:
                        reader.select([n])
                        with self.assertRaises(ValueError):reader.load(n,3)
                        self.assertNotIn((n,1),reader.records)
                path.write_bytes(good)
                with cls(root,{n:meta},direct=False) as reader:
                    reader.select([n]);tail=root/(n+".2");tail.rename(root/"late")
                    self.assertEqual(reader.load(n,3),(parts[:2],sum(meta["size"][:2])))
                    (root/"late").rename(tail)
                    self.assertEqual(reader.load(n,3),(parts,sum(meta["size"])))
                    self.assertEqual(reader.stats()["checked"],2)
                    if cls==ProfileReader:
                        report=reader.finish()
                        self.assertEqual([v[:3] for v in report["first"]],[[n,i,len(p)] for i,p in enumerate(parts)])
                        self.assertEqual(len(report["reads"]),5)
                        self.assertTrue(all(all(x>=0 for x in v[3:]) for v in report["first"]))
                    base=root/(n+".0");base.rename(root/"absent")
                    with self.assertRaises(FileNotFoundError):reader.load(n,3)
                    (root/"absent").rename(base)
