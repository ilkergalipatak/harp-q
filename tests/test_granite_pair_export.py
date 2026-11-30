from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_pair_fixture import sizes
from granite_pair_export import export_one


class PairExportTests(unittest.TestCase):
    def test_exact_order_rejects_corruption_and_never_overwrites(self):
        names=["l00_e00_input","l00_e00_output"]
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);pins=[[],[]];expected=bytearray()
            for s,pair in enumerate(sizes()):
                for p,n in enumerate(pair):
                    body=bytes([p+2*s])*n
                    (d/f"{names[p]}.{s}").write_bytes(body)
                    expected.extend(body);pins[p].append(sha256(body).hexdigest())
            out=d/"expert.hqgp1"
            self.assertEqual(export_one(d,out,names,pins),sha256(expected).hexdigest())
            self.assertEqual(out.read_bytes(),expected)
            with self.assertRaises(FileExistsError):export_one(d,out,names,pins)
            bad=d/"other.hqgp1";pins[1][-1]="0"*64
            with self.assertRaises(ValueError):export_one(d,bad,names,pins)
            self.assertFalse(bad.exists())
