import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from harpq.mc1_band_file import publish, fetch


class BandFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'optional'
        self.digits = np.arange(256*64, dtype='u1').reshape(256,64)
        self.spec = ('down0',256,256,3,tuple(hashlib.sha256(bytes([i])).hexdigest() for i in range(3)))
        self.pin = publish(self.path, self.spec, self.digits)

    def test_select_exact_aligned_extents_and_preserve_byte_coordinates(self):
        parts, reads = fetch(self.path, self.spec, self.pin, [0,1,3])
        self.assertEqual(reads, [(0,12288),(12288,8192),(24576,4096)])
        for i in (0,1,3):
            self.assertEqual(parts[i], self.digits[:,16*i:16*i+16].tobytes())
        self.assertEqual(set(parts), {0,1,3})
        with self.assertRaises(FileExistsError):
            publish(self.path,self.spec,self.digits)

    def test_missing_leaf_falls_back_but_wrong_ancestry_or_corrupt_leaf_is_not_trusted(self):
        self.assertEqual(fetch(self.path.with_name('absent'),self.spec,self.pin,[2]), ({},[]))
        self.assertEqual(fetch(self.path,self.spec,self.pin,[]), ({},[]))
        for invalid in ([1,1],[-1],[4],[True]):
            with self.assertRaises(ValueError):
                fetch(self.path,self.spec,self.pin,invalid)
        bad = (*self.spec[:-1], tuple('0'*64 for _ in range(3)))
        with self.assertRaises(ValueError):
            fetch(self.path,bad,self.pin,[1])
        with self.path.open('r+b') as f:
            f.seek(12288+8192);f.write(b'x')
        self.assertIn(0,fetch(self.path,self.spec,self.pin,[0])[0])
        with self.assertRaises(ValueError):
            fetch(self.path,self.spec,self.pin,[2])
        with self.path.open('r+b') as f:
            f.seek(4096);f.write(b'x')
        with self.assertRaises(ValueError):
            fetch(self.path,self.spec,self.pin,[0])
