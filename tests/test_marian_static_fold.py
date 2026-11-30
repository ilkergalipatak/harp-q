from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from harpq.marian_bands import StageBands, dense_levels, pack_fc2
from harpq.marian_static import fold_band


class StaticFoldTests(unittest.TestCase):
    def test_genuine_selected_frames_match_independent_dense_including_negative_zero(self):
        w=np.random.default_rng(620430).normal(size=(512,2048)).astype("f4")
        w[0,::5]=-0.0
        with TemporaryDirectory() as temp:
            root=Path(temp);r=StageBands(root,0,pack_fc2(root,0,w),direct=False)
            _,w4,w6,_=dense_levels(w)
            for b in range(8):
                sl=slice(256*b,256*(b+1));ref=w4.copy();ref[:,sl]=w6[:,sl]
                matrix,extent=fold_band(r,b)
                self.assertTrue(matrix.flags.c_contiguous)
                self.assertEqual(matrix.tobytes(),ref.tobytes())
                self.assertEqual(extent,[(b*40960,40960)])
            file=root/"fc2_0.2"
            with file.open("r+b") as f:f.write(b"BAD!")
            with self.assertRaises(ValueError):fold_band(r,0)
            file.unlink()
            matrix,extent=fold_band(r,7)
            self.assertEqual(extent,[])
            self.assertEqual(matrix.tobytes(),w4.tobytes())

    def test_unsealed_or_wrong_range_cannot_be_published(self):
        class Wrong:
            def fetch(self,b):return bytes(32768),[(4096,40960)]
        for b in (0,-1,8,True):
            with self.assertRaises(ValueError):fold_band(Wrong(),b)
