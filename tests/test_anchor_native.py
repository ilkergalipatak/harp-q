import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from harpq.anchor_packets import encode_stripe,frame
from harpq.anchor_native import CompactReader
from harpq.anchor_decode_check import check_scores
from harpq.anchor_decode_check import projection_ledger


class NativePrefix(unittest.TestCase):
    def test_native_ledger_detects_overread_and_reordered_equal_size_stages(self):
        index={n:{'shape':[128,256],'size':[12288]*4} for n in ['a','b']}
        p={'a':2,'b':3}; ledger=[['a',2,24576,16896],['b',3,36864,25088]]
        self.assertEqual(projection_ledger(index,p,['a','b'],ledger),[61440,41984])
        with self.assertRaises(ValueError):projection_ledger(index,p,['a','b'],ledger[::-1])
        ledger[0][2]+=4096
        with self.assertRaises(ValueError):projection_ledger(index,p,['a','b'],ledger)

    def test_parity_uses_all_logits_and_all_argmaxes_not_only_generated_ids(self):
        a=np.zeros((4,32000),'f4');a[:,0]=1
        b=a.copy();b[0,200]=.1
        with self.assertRaises(ValueError):check_scores(a,b)
        b=a.copy();b[1,1]=1.00001;a[1,1]=.99999
        with self.assertRaises(ValueError):check_scores(a,b)
        self.assertEqual(check_scores(a,a)['positions'],4)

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
