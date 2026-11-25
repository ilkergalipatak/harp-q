from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from embedding_row_pilot import dense_prefix


class EmbeddingOracleTests(unittest.TestCase):
    def test_reference_has_one_batch_then_47_positions(self):
        x=np.zeros((1,47,32000),np.float32);x[0,18,123]=7;x[0,19,123]=8
        y=dense_prefix(x)
        self.assertEqual(y.shape,(19,32000))
        self.assertEqual(y[-1,123],7)
        for bad in (x[0],x[:,:19],x.transpose(1,0,2),x.astype('f2')):
            with self.assertRaises(ValueError):dense_prefix(bad)
