"""The bounded reference keeps only verified packed stages between projections."""
import tempfile
import unittest
from pathlib import Path
import subprocess
import sys

import numpy as np

from harpq.chunk_container import write_chunked_container
from harpq.quantization import dequantize_prefix, quantize_progressive
from harpq.oracle_weights import PackedOracleWeights


class OracleWeightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'pack'
        rng = np.random.default_rng(127)
        self.weights = {n:quantize_progressive(rng.normal(size=s).astype('f4'))
                        for n,s in [('narrow',(129,23)),('wide',(9,513))]}
        write_chunked_container(self.path,self.weights,max_packet_bytes=8192)
        self.shapes = {n:q.original_shape for n,q in self.weights.items()}

    def test_only_requested_matrix_and_prefix_materialized(self):
        source = PackedOracleWeights(self.path,self.shapes)
        self.assertEqual(source.max_dense_bytes,9*513*4)
        self.assertEqual(source.packed_bytes,sum(s.packed_codes.nbytes+s.scales.nbytes
            for q in self.weights.values() for s in q.stages))
        for prefix in (2,4,1,3):
            for n,q in self.weights.items():
                w = source.decode(n,prefix)
                np.testing.assert_array_equal(w,dequantize_prefix(q,prefix))
                w.fill(123)  # modifying the returned matrix must not alter future calls
        with self.assertRaises(ValueError): source.decode('wide',0)
        with self.assertRaises(ValueError): source.decode('wide',5)

    def test_coverage_and_shape_are_checked_before_use(self):
        for shapes in ({'wide':(9,513)},self.shapes|{'wide':(513,9)}):
            with self.assertRaises(ValueError): PackedOracleWeights(self.path,shapes)

    def test_measured_streaming_cannot_select_dense_oracle(self):
        script=Path(__file__).resolve().parents[1]/'scripts'/'check_streamed_tinyllama.py'
        out=self.path.parent/'must-not-exist'
        for mode in ('stream','traffic'):
            result=subprocess.run([sys.executable,str(script),'--mode',mode,'--output',str(out),
                                   '--one-matrix-reference'],capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertIn('requires --mode reference',result.stderr)
            self.assertFalse(out.exists())
