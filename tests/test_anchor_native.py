import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from harpq.anchor_packets import encode_stripe,frame
from harpq.anchor_native import CompactReader


class NativePrefix(unittest.TestCase):
    def test_stage_major_stripes_and_authenticated_fallback(self):
        with TemporaryDirectory() as t:
            root=Path(t);parts=[encode_stripe(np.full((128,256),v,'f4')) for v in (-.25,1.75)]
            files=[bytearray() for _ in range(4)]
            for j,stripe in enumerate(parts):
                parent=bytes(32)
                for i,body in enumerate(stripe):
                    blob=frame('q',128*j,256,i,parent,body);files[i].extend(blob);parent=hashlib.sha256(blob).digest()
            for i,data in enumerate(files):(root/f'q.{i}').write_bytes(data)
            m={'shape':[256,256],'size':list(map(len,files)),'sha':[hashlib.sha256(v).hexdigest() for v in files]}
            r=CompactReader(root,{'q':m},direct=False);out=np.empty(r.max_payload,'u1')
            for d in (1,2,3,4):
                used,n,got=r.load('q',d,out)
                expected=b''.join(s[i] for i in range(d) for s in parts)
                self.assertEqual((used,n,out[:got].tobytes()),(d,sum(m['size'][:d]),expected))
            # Unrequested residuals must not be consulted, even when corrupt.
            (root/'q.3').write_bytes(bytes(len(files[3])));r.load('q',3,out)
            with self.assertRaises(ValueError):r.load('q',4,out)
            (root/'q.1').unlink()
            self.assertEqual(r.load('q',4,out)[0],1)
            (root/'q.0').unlink()
            with self.assertRaises(FileNotFoundError):r.load('q',4,out)

    def test_resealed_wrong_parent_not_admitted(self):
        with TemporaryDirectory() as t:
            root=Path(t);b=encode_stripe(np.ones((128,128),'f4'))
            data=[frame('q',0,128,i,bytes([i])*32,v) for i,v in enumerate(b)]
            for i,x in enumerate(data):(root/f'q.{i}').write_bytes(x)
            m={'shape':[128,128],'size':list(map(len,data)),'sha':[hashlib.sha256(x).hexdigest() for x in data]}
            r=CompactReader(root,{'q':m},direct=False)
            with self.assertRaises(ValueError):r.load('q',2,np.empty(r.max_payload,'u1'))
