import os
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_pair_fixture import sizes, fetch


class PairFixtureTests(unittest.TestCase):
    def test_only_complete_stage_pairs_fallback_and_requested_bytes_authenticate(self):
        groups=[[bytes([2*s+p])*n for p,n in enumerate(pair)] for s,pair in enumerate(sizes())]
        pins=[[sha256(x).hexdigest() for x in g] for g in groups]
        with tempfile.TemporaryFile() as f:
            for g in groups[:3]: f.write(b"".join(g))
            f.flush()
            w6=f.tell()
            self.assertEqual(fetch(f.fileno(),pins,0,4),(3,0,w6))
            self.assertEqual(fetch(f.fileno(),pins,3,4),(3,w6,0))
            f.write(groups[3][0]);f.flush()
            with self.assertRaises(ValueError):fetch(f.fileno(),pins,0,4)
            f.write(groups[3][1]);f.flush()
            self.assertEqual(fetch(f.fileno(),pins,3,4),(4,w6,sum(sizes()[3])))
            os.pwrite(f.fileno(),b"!",w6)
            with self.assertRaises(ValueError):fetch(f.fileno(),pins,3,4)
            self.assertEqual(fetch(f.fileno(),pins,0,3),(3,0,w6))
