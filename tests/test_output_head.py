import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from harpq.output_head import inspect_head


class OutputHeadTests(unittest.TestCase):
    def inspect(self,a,*,key='lm_head.weight',pin=None,suffix=b''):
        a=np.array(a,dtype='<f4').reshape(-1,2)
        header=json.dumps({key:dict(dtype='F32',shape=list(a.shape),data_offsets=[0,a.nbytes])}).encode()
        data=struct.pack('<Q',len(header))+header+a.tobytes()+suffix
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'weight';f.write_bytes(data)
            return inspect_head(f,pin or hashlib.sha256(data).hexdigest(),a.shape,slab_rows=2)

    def test_signed_zero_tail_and_each_bfloat_slab_round_trip_byte_for_byte(self):
        a=np.array([0.,-0.,2**-130,-2**60,1.5,-2.25],dtype='<f4')
        report=self.inspect(a)
        packed=(a.view('<u4')>>16).astype('<u2').tobytes()
        self.assertEqual(report['exact_format'],'BF16')
        self.assertEqual(report['mismatches'],{'BF16':0,'F16':2})
        self.assertEqual(report['compact_sha256'],hashlib.sha256(packed).hexdigest())
        self.assertEqual(report['slab_sha256'],[hashlib.sha256(packed[:8]).hexdigest(),
                                                hashlib.sha256(packed[8:]).hexdigest()])
        self.assertEqual(report['compact_payload_bytes'],12)

    def test_half_only_or_neither_is_not_silent_bfloat_rounding(self):
        r=self.inspect([1+2**-10,2**-24])
        self.assertEqual(r['exact_format'],'F16')
        self.assertEqual(r['mismatches'],{'BF16':1,'F16':0})
        r=self.inspect([1+2**-23,1.])
        self.assertIsNone(r['exact_format'])
        self.assertIsNone(r['compact_sha256'])
        self.assertEqual(r['slab_sha256'],[])

    def test_wrong_tensor_hash_extra_payload_and_nonfinite_are_rejected(self):
        for kwargs in [dict(key='model.embed_tokens.weight'),dict(pin='f'*64),dict(suffix=b'x')]:
            with self.assertRaises(ValueError):self.inspect([1,0],**kwargs)
        with self.assertRaises(ValueError):self.inspect([np.inf,0])

    def test_compact_file_is_standard_aligned_and_never_overwrites(self):
        from harpq.output_head import export_head
        for fmt in ('BF16','F16'):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);source=root/'src';out=root/'compact';shape=(3,2048)
                vals=[-0.,1.5] if fmt=='BF16' else [-0.,1+2**-10]
                a=np.resize(np.array(vals,dtype='<f4'),shape)
                header=json.dumps({'lm_head.weight':dict(dtype='F32',shape=list(shape),data_offsets=[0,a.nbytes])}).encode()
                src=struct.pack('<Q',len(header))+header+a.tobytes()
                source.write_bytes(src)
                pin=hashlib.sha256(src).hexdigest();r=inspect_head(source,pin,shape,slab_rows=2)
                with self.assertRaises(ValueError):export_head(source,r|{'slab_sha256':['f'*64]*2},out)
                self.assertFalse(out.exists())
                digest=export_head(source,r,out);raw=out.read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),digest)
                size,=struct.unpack('<Q',raw[:8])
                self.assertEqual(8+size,4096)
                self.assertEqual(json.loads(raw[8:4096]),{'lm_head.weight':dict(dtype=fmt,shape=list(shape),
                                                                               data_offsets=[0,a.size*2])})
                words=np.frombuffer(raw[4096:],dtype='<u2')
                back=((words.astype('<u4')<<16).view('<f4') if fmt=='BF16' else words.view('<f2').astype('<f4'))
                self.assertEqual(back.tobytes(),a.tobytes())
                with self.assertRaises(FileExistsError):export_head(source,r,out)
                self.assertEqual(out.read_bytes(),raw)
                source.write_bytes(src+b'x')
                with self.assertRaises(ValueError):export_head(source,r,root/'unpublished')
                self.assertEqual({p.name for p in root.iterdir()},{'src','compact'})
