import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class WireScoreFiles(unittest.TestCase):
    def test_full_horizon_fits_without_loosening_short_file_or_digest_gate(self):
        from audit_anchor_wire import read_score_rows
        with TemporaryDirectory() as t:
            f=Path(t)/'scores.npy'
            np.save(f,np.zeros((32,32000),'f4'),allow_pickle=False)
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            self.assertEqual(read_score_rows(f,digest,32).shape,(32,32000))
            with self.assertRaises(ValueError):read_score_rows(f,digest,4)
            with self.assertRaises(ValueError):read_score_rows(f,'0'*64,32)
