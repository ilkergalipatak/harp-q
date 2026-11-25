import tempfile
import unittest
from pathlib import Path
import numpy as np

from harpq.group_balance import balanced_w4, repair_w4_suffix
from harpq.quantization import dequantize_prefix, progressive_matmul, quantize_progressive
from harpq.chunk_container import write_chunked_container, ChunkedContainerReader
from harpq.chunk_codec import reassemble_chunks


class W4SuffixTests(unittest.TestCase):
    def test_frozen_lower_packets_and_refit_from_new_residual(self):
        rng=np.random.default_rng(312)
        w=rng.normal(size=(256,384)).astype('f4');old=quantize_progressive(w)
        pair,_=balanced_w4(w,old);fixed=repair_w4_suffix(w,pair)
        oracle=quantize_progressive(w-dequantize_prefix(pair,2),stage_count=2)
        self.assertEqual(fixed.payload_bytes,old.payload_bytes)
        for i,s in enumerate(fixed.stages):
            target=pair.stages[i] if i<2 else oracle.stages[i-2]
            np.testing.assert_array_equal(s.packed_codes,target.packed_codes)
            np.testing.assert_array_equal(s.scales.view('u2'),target.scales.view('u2'))
        self.assertFalse(np.array_equal(old.stages[2].packed_codes,fixed.stages[2].packed_codes))
        x=rng.normal(size=(3,384)).astype('f4')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'weights';write_chunked_container(folder,{'x':fixed})
            with ChunkedContainerReader(folder) as reader:
                l=reader.layout('x')
                for p in (1,2,3,4):
                    q=reassemble_chunks(l,{(s,i):reader.read_chunk('x',s,i) for s in range(p)
                                           for i in range(l.chunk_count)},prefix=p)
                    np.testing.assert_array_equal(dequantize_prefix(q,p),dequantize_prefix(fixed,p))
                    np.testing.assert_allclose(progressive_matmul(x,q,prefix=p),x@dequantize_prefix(q,p).T,rtol=1e-4,atol=1e-4)

    def test_reject_stale_full_checkpoint_and_mismatched_source(self):
        w=np.ones((128,128),'f4');old=quantize_progressive(w);pair,_=balanced_w4(w,old)
        for source,q in [(w,old),(w[:64],pair),(w.astype('f8'),pair),(w*np.inf,pair)]:
            with self.subTest(),self.assertRaises(ValueError):repair_w4_suffix(source,q)
