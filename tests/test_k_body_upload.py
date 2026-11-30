import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class BodyUploadTests(unittest.TestCase):
    def test_only_owned_immutable_complete_planes(self):
        from k_body_upload import geometry
        for w in (64,80,82):
            self.assertEqual(geometry(bytes(w*3),w),(3,w))
        for buf,w in ((bytearray(64),64),(memoryview(bytes(64)),64),(bytes(64),32),
                      (bytes(63),64),(b"",64),(bytes(82),True)):
            with self.assertRaises(ValueError):geometry(buf,w)

    @unittest.skipUnless(os.environ.get("HARPQ_K_EXPAND_LIB"),"requires qualified CUDA runtime and physical GPU 0")
    def test_embedded_nuls_and_nondefault_stream_keep_exact_bytes(self):
        import torch
        from k_body_upload import BodyUpload, RUNTIME
        from run_k_aux_memory import GPU,wsl
        class Engine:
            host_plane=staticmethod(lambda v:("host",v))
            device_plane=staticmethod(lambda v,w:("device",w))
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU)
            with torch.cuda.stream(torch.cuda.Stream()):
                e=Engine();upload=BodyUpload(e);total=0
                for w in (64,80,82):
                    body=bytes(range(w))*97;total+=len(body)
                    self.assertIs(e.host_plane(body),body)
                    gpu=e.device_plane(body,w)
                    self.assertEqual(gpu.cpu().numpy().tobytes(),body)
                    self.assertEqual(gpu.shape,(97,w))
                self.assertEqual(upload.finish(),dict(runtime=RUNTIME,planes=3,bytes=total))
                self.assertEqual(e.host_plane(b"x"),("host",b"x"))
