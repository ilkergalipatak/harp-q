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
