from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harpq.publication_assets import GRANITE, WMT, fetch_pinned


class PublicationAssetsTests(unittest.TestCase):
    def test_exact_acquisition_contract(self):
        self.assertEqual(list(WMT[2]), ["en-de_DE.jsonl"])
        self.assertEqual(sum(n for n,_ in WMT[2].values()), 844048)
        self.assertEqual(len(GRANITE[2]), 9)
        shards = [n for n in GRANITE[2] if n.endswith(".safetensors")]
        self.assertEqual(sum(GRANITE[2][n][0] for n in shards), 2669276864)

    def test_verified_resume_never_reads_network_and_rejects_changed_content(self):
        spec = ("example.invalid/fixture", "a"*40, {"file": (3, sha256(b"abc").hexdigest())})
        with TemporaryDirectory() as tmp:
            dst = Path(tmp); (dst/"file").write_bytes(b"abc")
            result=fetch_pinned(dst,spec)
            self.assertEqual(result["total_bytes"], 3)
            (dst/"file").write_bytes(b"abd")
            with self.assertRaises(ValueError):
                fetch_pinned(dst,spec)
