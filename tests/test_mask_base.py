from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np


class MaskBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from harpq.mask_base import MaskBaseCodec
        tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(tmp.cleanup)
        root=Path(__file__).resolve().parents[1];lib=Path(tmp.name)/'mask.so'
        subprocess.run(['c++','-O2','-std=c++17','-shared','-fPIC',
                        str(root/'native/src/mask_base.cpp'),'-o',str(lib)],check=True)
        cls.codec=MaskBaseCodec(lib)

    def test_exact_tags_indices_and_stripe_scales(self):
        scales=bytes(range(256));octets=bytes([0,128,129,51])+bytes(2044)
        codes=bytearray()
        for mask in octets:
            for j in (0,4):
                codes.append(sum((((mask>>(j+k))&1) | (((0xa5>>(j+k))&1)<<1))<<(2*k) for k in range(4)))
        stage=scales+codes+scales[::-1]+codes
        w,stats=self.codec.encode(stage,256,128);b=w.tobytes()
        self.assertEqual(b[:4],struct.pack('<I',1))
        self.assertEqual(b[4:516],scales+scales[::-1])
        self.assertEqual(b[516:516+4096],bytes([0xa5])*4096)
        desc=516+4096;payload=desc+32*40
        self.assertEqual(struct.unpack_from('<I4BII',b,desc),(0,0,2,2,2,10,12))
        self.assertEqual(b[payload:payload+2],bytes([7|(21<<3),51]))
        self.assertEqual(stats['classes'],[4090,2,2,2])
        self.assertEqual(self.codec.decode(w,256,128).tobytes(),stage)
        for i,val in ((desc+4,1),(payload,255),(len(b)-1,1)):
            bad=w.copy();bad[i]=val
            with self.assertRaises(ValueError):self.codec.decode(bad,256,128)

    def test_raw_fallback_and_truncation(self):
        stage=bytes(256)+bytes([0xff])*4096
        w,_=self.codec.encode(stage,128,128)
        self.assertEqual(w.tobytes(),bytes(4)+stage)
        self.assertEqual(self.codec.decode(w,128,128).tobytes(),stage)
        with self.assertRaises(ValueError):self.codec.decode(w[:-1],128,128)

    def test_every_octet_and_sign_pattern_across_a_group_boundary(self):
        rng=np.random.default_rng(24165);stage=np.zeros(4352,'u1')
        stage[:256]=rng.integers(0,256,256,dtype='u1')
        masks=np.zeros(2048,'u1');masks[19:275]=np.arange(256,dtype='u1')
        signs=rng.integers(0,256,len(masks),dtype='u1')
        for i,(m,s) in enumerate(zip(masks.tolist(),signs.tolist())):
            for j in (0,4):
                stage[256+2*i+j//4]=sum((((m>>(k+j))&1)|(((s>>(k+j))&1)<<1))<<(2*k) for k in range(4))
        w,stats=self.codec.encode(stage,128,128)
        self.assertEqual(w[0],1)
        self.assertEqual(stats['classes'],[1793,8,28,219])
        np.testing.assert_array_equal(self.codec.decode(w,128,128),stage)
