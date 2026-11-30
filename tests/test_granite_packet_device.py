import os
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


@unittest.skipUnless(os.environ.get("HARPQ_PAGE_CUDA_LIB"),"requires physical GPU 0 and Linux O_DIRECT")
class GranitePacketDeviceTests(unittest.TestCase):
    def test_mixed_fallback_uploads_only_the_available_quantized_prefix(self):
        import torch
        from granite_packet_device import PackedExperts
        from harpq import mixtral_wsl as wsl
        from harpq.anchor_native import CompactReader
        from harpq.granite_progressive import dense_weight,name_for,write_matrix
        gpu="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
        rng=np.random.default_rng(620413);ids=[1,2,4,8,16,18,25,31]
        with wsl.gpu_lock(gpu),tempfile.TemporaryDirectory() as tmp:
            wsl.verify_cuda_mask(gpu)
            root=Path(tmp);m={};ws=[]
            for e in ids:
                n=name_for(0,e,"input");weight=rng.normal(size=(128,256)).astype("f4")
                m[n]=write_matrix(root,n,weight)
                if e==4:(root/(n+".2")).unlink()
                ws.append(torch.from_numpy(dense_weight(weight,2 if e==4 else 4)).cuda().bfloat16())
            reader=CompactReader(root,m);proj=PackedExperts(reader,0,"input",4,np.empty((8,reader.max_payload),"u1"))
            x=torch.from_numpy(rng.normal(size=(8,256)).astype("f4")).cuda().bfloat16()
            out=proj(x,[int(i in ids) for i in range(32)])
            ref=torch.cat([torch.nn.functional.linear(x[j:j+1],w) for j,w in enumerate(ws)])
            self.assertTrue(torch.equal(ref,out))
            self.assertEqual([v[:2] for v in proj.trace[0]],[[e,2 if e==4 else 4] for e in ids])
