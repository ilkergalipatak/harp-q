import unittest
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from harpq.qhost import DownWitness
from harpq.anchor_packets import encode_stripe,decode_stripe

class DownTests(unittest.TestCase):
    def test_large_row_warm_bytes_exclude_exactly_32_down_weights(self):
        from harpq.qhost import host_bill
        for warm in (False,True):
            n=int(warm)*32
            self.assertEqual(host_bill(warm,[123,2133196800],n,n*46792704),
                             ([123,2133196800-1497366528*warm],[1835008*warm,524288*warm]))
        for args in [(True,31,1497366528),(True,32,100),(False,1,10)]:
            with self.assertRaises(ValueError):host_bill(args[0],[0,2133196800],*args[1:])

    def test_order_shape_and_complete_capture(self):
        w=DownWitness(2,3,2)
        x=np.arange(3,dtype="f4");y=x[:2].copy()
        with self.assertRaises(ValueError):w.add(1,x,y)
        with self.assertRaises(ValueError):w.add(0,x[:2],y)
        w.add(0,x,y)
        with self.assertRaises(ValueError):w.finish(1)
        w.add(1,x,y);x[0]=5
        a,b=w.finish(1)
        self.assertEqual(a.shape,(1,2,3));self.assertEqual(b.shape,(1,2,2))
        self.assertEqual(a[0,0,0],0)

class HostDots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        so=Path(cls.tmp.name)/"host.so";src=Path(__file__).resolve().parents[1]/"native/src/host_down.cpp"
        subprocess.run(["c++","-O2","-std=c++17","-fPIC","-shared",str(src),"-o",str(so)],check=True)
        cls.lib=ct.CDLL(str(so));p=ct.c_void_p;i=ct.c_int;s=ct.c_size_t
        cls.lib.hq_host_repack.argtypes=[p,s,p,s,i,i,i]
        cls.lib.hq_host_dot.argtypes=[p,s,p,s,p,s,i,i,i]

    def test_repack_is_lossless_and_dot_is_close(self):
        rng=np.random.default_rng(229);r,c=256,384
        w=rng.standard_normal((r,c),dtype="f4");w[:3,:128]=0
        stripes=[encode_stripe(z) for z in np.split(w,2)]
        x=rng.standard_normal(c,dtype="f4");y=np.empty(r,"f4")
        for d in (3,4):
            raw=b"".join(b[i] for i in range(d) for b in stripes)
            packed=np.empty(len(raw),"u1");ptr=packed.ctypes.data
            pack=lambda dr,sz:self.lib.hq_host_repack(raw,len(raw),ptr,sz,r,c,dr)
            self.assertNotEqual(pack(d,len(raw)-1),0);self.assertNotEqual(pack(2,len(raw)),0)
            self.assertEqual(pack(d,len(raw)),0)
            scale=packed[:r*c//64].view("<f2").astype("f4").reshape(-1,1)
            a=packed[r*c//64:];ref=np.concatenate([decode_stripe(b[:d],c) for b in stripes])
            if d==3:
                b0,b1,b2=a.reshape(-1,3,16).transpose(1,0,2)
                b3=(b0>>6)|((b1>>4)&12)|((b2>>2)&48)
                q=np.stack([b0,b1,b2,b3],axis=1)&63
                q=((q.astype("i2")+32)%64)-32
            else:q=a.view("i1")
            np.testing.assert_array_equal((q.reshape(-1,128)*scale/(4 if d==3 else 16)).reshape(r,c),ref)
            dot=lambda nx:self.lib.hq_host_dot(ptr,len(raw),x.ctypes.data,nx,y.ctypes.data,r,r,c,d)
            self.assertNotEqual(dot(c-1),0);self.assertEqual(dot(c),0)
            np.testing.assert_allclose(y,ref.astype("f8")@x,atol=6e-5,rtol=2e-5)
