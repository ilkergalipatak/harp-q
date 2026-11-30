import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from harpq.k_anchor import WIDTH,split
from harpq.k_rows import RowDot
from harpq.k_host import HostDot
from harpq.integrity import crc32c,sha256_file


@unittest.skipUnless(os.environ.get("HARPQ_K_ROWS_LIB"),"requires the native compressed RAM-row study ABI")
class NativeRowTests(unittest.TestCase):
    def test_same_bytes_prefixes_and_exact_corrected_dot_after_discarding_source(self):
        lib=os.environ["HARPQ_K_ROWS_LIB"];op=RowDot(lib);old=HostDot(lib)
        rng=np.random.default_rng(620371)
        for kind,widths in WIDTH.items():
            raw=rng.integers(256,size=(128*3,sum(widths)),dtype="u1")
            if kind=="Q4_K":raw[:,:4]=np.array([.007,.006],"<f2").view("u1")
            else:raw[:,-2:]=np.array([.007],"<f2").view("u1")
            parts=split(kind,raw);rows=op.pack(kind,parts,128,768)
            self.assertEqual(rows.nbytes,sum(map(len,parts)))
            del parts
            np.testing.assert_array_equal(rows.raw,raw)
            x=rng.normal(size=768).astype("f")
            for k in range(1,len(widths)+1):self.assertEqual(rows[:k],split(kind,raw)[:k])
            np.testing.assert_array_equal(op(kind,rows,128,768,x,"q8x2"),
                                          old(kind,split(kind,raw),128,768,x,"q8x2"))
            with self.assertRaises(ValueError):op.pack(kind,rows[:1],128,768)
            with self.assertRaises(ValueError):op(kind,rows,256,768,x,"q8x2")

    @unittest.skipUnless(os.environ.get("HARPQ_K_FUSED_LIB"),"requires the physical CUDA fused projector")
    def test_missing_tail_retries_before_native_row_admission_then_no_reread(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        import torch
        from harpq.k_anchor import put
        from k_rows_device import RowResident
        from run_k_aux_memory import GPU,wsl
        from test_k_fused_device import reference_weights
        lib=os.environ["HARPQ_K_ROWS_LIB"]
        rng=np.random.default_rng(63241);raw=rng.integers(256,size=(128,144),dtype="u1")
        raw[:,:4]=np.array([.007,.006],"<f2").view("u1")
        n="blk.0.ffn_up.weight";x=rng.normal(size=256).astype("f")
        with wsl.gpu_lock(GPU), TemporaryDirectory() as tmp:
            wsl.verify_cuda_mask(GPU);root=Path(tmp)
            m=put(root,n,"Q4_K",128,256,split("Q4_K",raw))
            e=RowResident(root,{n:m},{"ffn":n},crc32c,ram=raw.nbytes,gpu=0,extra=0,
                          host_lib=lib,host_sha=sha256_file(lib),host_mode="q8x2",library=os.environ["HARPQ_K_FUSED_LIB"])
            tail=root/(n+".1");tail.rename(root/"later")
            try:
                e.planes(n,2);self.assertNotIn(n,e.host)
                vec=torch.tensor(x,device="cuda")
                e.in_block=True
                for depth in (1,2):
                    if depth==2:(root/"later").rename(tail)
                    e.ahead.begin([(n,2)])
                    planes=e.planes(n,2);e.ahead.end()
                    got=e.project("Q4_K",planes,128,256,vec).cpu().numpy()
                    np.testing.assert_allclose(got,reference_weights("Q4_K",raw,depth).reshape(128,256)@x,
                                               atol=2e-4,rtol=1e-4)
                    self.assertEqual(e.traffic[-1][1:3],[depth,sum(m["size"][:depth])])
                self.assertEqual(e.occupancy()[0],raw.nbytes)
                tail.unlink();(root/(n+".0")).unlink()
                got=e.scheduled_linear("ffn",vec,"full").cpu().numpy()
                ref=HostDot(lib)("Q4_K",split("Q4_K",raw),128,256,x,"q8x2")
                np.testing.assert_array_equal(got,ref)
                self.assertEqual(e.traffic[-1],[n,2,0,0])
            finally:e.ahead.close()
