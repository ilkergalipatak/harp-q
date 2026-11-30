import os
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from harpq.k_anchor import WIDTH


class StripeTests(unittest.TestCase):
    def test_row_partition_is_exact_noncopying_and_keeps_plane_dependencies(self):
        from harpq.k_stripe import quarters
        rows,cols=1024,512
        for kind,widths in WIDTH.items():
            planes=[bytearray([i+1])*(rows*cols//256*w) for i,w in enumerate(widths)]
            dev,host=quarters(kind,planes,rows,cols)
            for i,(d,h,p) in enumerate(zip(dev,host,planes,strict=True)):
                self.assertIs(d.obj,p);self.assertIs(h.obj,p);self.assertEqual(bytes(d)+bytes(h),p)
                self.assertEqual(len(d),256*cols//256*widths[i]);p[len(d)]=9;self.assertEqual(h[0],9)
            for bad in (planes[:-1],planes[:-1]+[bytearray(17)]):
                with self.assertRaises(ValueError):quarters(kind,bad,rows,cols)
            with self.assertRaises(ValueError):quarters(kind,planes,128,cols)

    def test_same_three_clients_reverse_at_each_history(self):
        from harpq.k_stripe import design
        seq=list(design());self.assertEqual(len(seq),12)
        for row,h in ((1,"own"),(3,"common")):
            modes=[[n.rsplit("-",1)[1] for n,r,m,_,g,_ in seq if n[1]==str(j) and (r,m,g)==(row,h,4)] for j in (0,1)]
            self.assertEqual(set(modes[0]),{"cpu","serial","overlap"})
            self.assertEqual(modes[1],modes[0][::-1])

    def test_receipt_rejects_wrong_bytes_rows_or_serial_work_still_pending(self):
        from audit_k_stripe import check_stripe
        name="blk.2.ffn_up.weight"
        m=dict(kind="Q4_K",shape=[512,256])
        good=[name,128,384,128*144,False,True,10,1]
        check_stripe(good,name,m,"serial")
        for i,value in ((1,127),(2,383),(3,128*144-1),(4,True),(5,False),(6,0)):
            with self.subTest(i=i), self.assertRaises(ValueError):
                check_stripe(good[:i]+[value]+good[i+1:],name,m,"serial")
        check_stripe(good[:4]+[True,False]+good[6:],name,m,"overlap")

    @unittest.skipUnless(all(os.environ.get(k) for k in ("HARPQ_K_HOST_LIB","HARPQ_K_FUSED_LIB")),
                         "requires WSL GPU 0 and native corrected-dot and packed CUDA libraries")
    def test_cpu_gpu_row_order_and_missing_residual_fallback(self):
        from tempfile import TemporaryDirectory
        import numpy as np
        import torch
        from harpq.integrity import crc32c,sha256_file
        from harpq.k_anchor import put,split
        from k_stripe_device import StripeResident
        from run_k_aux_memory import GPU,wsl
        lib=os.environ["HARPQ_K_HOST_LIB"];rng=np.random.default_rng(620385)
        n="blk.0.ffn_up.weight";x=rng.normal(size=256).astype("f")
        with wsl.gpu_lock(GPU),TemporaryDirectory() as tmp:
            wsl.verify_cuda_mask(GPU)
            vec=torch.tensor(x,device="cuda").view(1,1,-1)
            for kind,widths in WIDTH.items():
                raw=rng.integers(256,size=(512,sum(widths)),dtype="u1")
                if kind=="Q4_K":raw[:,:4]=np.array([.007,.006],"<f2").view("u1")
                else:raw[:,-2:]=np.array([.007],"<f2").view("u1")
                parts=split(kind,raw);root=Path(tmp)/kind;root.mkdir()
                meta=put(root,n,kind,512,256,parts)
                for mode in ("serial","overlap"):
                    e=StripeResident(root,{n:meta},{"ffn":n},crc32c,ram=raw.nbytes,gpu=0,extra=0,
                                     host_lib=lib,host_sha=sha256_file(lib),host_mode="q8x2",
                                     stripe_mode=mode,library=os.environ["HARPQ_K_FUSED_LIB"])
                    try:
                        planes=e.planes(n,len(parts))
                        full=e.project(kind,planes,512,256,vec).cpu().numpy().ravel()
                        cpu=e.dot(kind,parts,512,256,x,"q8x2")
                        got=e.scheduled_linear("ffn",vec,"full").cpu().numpy().ravel()
                        e.ring.release()
                        np.testing.assert_array_equal(got,np.r_[full[:128],cpu[128:]])
                        self.assertEqual(e.traffic[-1],[n,len(parts),0,raw.nbytes//4])
                        for depth in range(1,len(parts)):
                            e.host[n]=parts[:depth]
                            got=e.scheduled_linear("ffn",vec,"full").cpu().numpy().ravel()
                            np.testing.assert_array_equal(got,e.dot(kind,parts[:depth],512,256,x,"q8x2"))
                            self.assertEqual(e.traffic[-1],[n,depth,0,0])
                        self.assertEqual(len(e.stripes),1)
                    finally:
                        if e.ring:e.ring.close()
                        e.ahead.close()
