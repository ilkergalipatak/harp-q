import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from harpq.marian_assets import FILES,verify_asset


class MarianAssetsTests(unittest.TestCase):
    def test_one_checkpoint_and_exact_budget(self):
        self.assertEqual(sum(s for s,_ in FILES.values()),300771757)
        self.assertEqual([k for k in FILES if k.endswith(".bin")],["pytorch_model.bin"])

    def test_verifies_git_and_lfs_objects_and_rejects_substitution(self):
        with TemporaryDirectory() as root:
            f=Path(root)/"fixture";f.write_bytes(b"hi")
            git=hashlib.sha1(b"blob 2\x00hi").hexdigest();h=hashlib.sha256(b"hi").hexdigest()
            self.assertEqual(verify_asset(f,2,git),h);self.assertEqual(verify_asset(f,2,h),h)
            f.write_bytes(b"ho")
            with self.assertRaises(ValueError):verify_asset(f,2,git)
            with self.assertRaises(ValueError):verify_asset(f,2,h)
            with self.assertRaises(ValueError):verify_asset(f,3,h)
