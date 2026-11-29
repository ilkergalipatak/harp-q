from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from harpq.anchor_native import CompactReader
from harpq.anchor_packets import encode_stripe,frame


class FrameAuth(unittest.TestCase):
    def test_unadmitted_or_reordered_frames_are_not_released(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);cols=128;frames=[[] for _ in range(4)]
            for row in range(2):
                parts=encode_stripe(np.full((128,cols),1+row,np.float32));parent=bytes(32)
                for i,body in enumerate(parts):
                    b=frame('q',row*128,cols,i,parent,body);frames[i].append(b);parent=sha256(b).digest()
            files=[b''.join(stage) for stage in frames]
            m={'q':{'shape':[256,cols],'size':list(map(len,files)),
                    'sha':[sha256(v).hexdigest() for v in files]}}
            path=root/'q.0';swapped=b''.join(reversed(frames[0]))
            r=CompactReader(root,m,direct=False,auth_workers=4);out=np.full(r.max_payload,123,'u1')
            try:
                path.write_bytes(swapped)
                with self.assertRaisesRegex(ValueError,'manifest'):r.load('q',1,out)
                self.assertFalse(r.receipts);self.assertTrue(np.all(out==123))
                path.write_bytes(files[0]);self.assertEqual(r.load('q',1,out)[0],1)
                path.write_bytes(swapped);out.fill(123)
                with self.assertRaisesRegex(ValueError,'admitted'):r.load('q',1,out)
                self.assertTrue(np.all(out==123))
            finally:r.close()

    def test_admitted_frames_preserve_every_prefix_and_detect_subsequent_corruption(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);files=[bytearray() for _ in range(4)]
            for row in range(8):
                parts=encode_stripe(np.full((128,256),row/3,np.float32));parent=bytes(32)
                for i,body in enumerate(parts):
                    b=frame('q',row*128,256,i,parent,body)
                    files[i].extend(b);parent=sha256(b).digest()
            m={'q':{'shape':[1024,256],'size':list(map(len,files)),
                    'sha':[sha256(v).hexdigest() for v in files]}}
            for i,b in enumerate(files):(root/f'q.{i}').write_bytes(b)
            old=CompactReader(root,m,direct=False)
            r=CompactReader(root,m,direct=False,auth_workers=4)
            x=np.empty(old.max_payload,'u1');y=x.copy()
            try:
                for d in (4,1,2,3,4):
                    got=r.load('q',d,y)
                    self.assertEqual(got,old.load('q',d,x));np.testing.assert_array_equal(x[:got[2]],y[:got[2]])
                # Reuse the same reader after each failed warm verification. Probe each worker's last
                # byte (including padding), not merely the header or first stripe.
                path=root/'q.1';original=files[1]
                for k in range(1,5):
                    bad=original.copy();bad[k*len(bad)//4-1]^=1;path.write_bytes(bad)
                    with self.assertRaises(ValueError):r.load('q',4,y)
                path.write_bytes(original)
                self.assertEqual(r.load('q',4,y),old.load('q',4,x))
                np.testing.assert_array_equal(x,y)
                path.unlink();self.assertEqual(r.load('q',4,y)[0],1)
            finally:r.close();old.close()
