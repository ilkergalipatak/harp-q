import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from harpq.v4_prefix import decode_body


class ExactHostDot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('c++')
        if not compiler:
            raise unittest.SkipTest('native C++17 compiler not installed')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        path=Path(cls.tmp.name)/'dot.so'
        subprocess.run([compiler,'-O2','-std=c++17','-ffp-contract=off','-shared','-fPIC',
                        str(Path(__file__).resolve().parents[1]/'native/src/v4_host_up.cpp'),
                        '-o',str(path)],check=True)
        fn=ct.CDLL(str(path)).hq_v4_host_up
        fn.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,
                     ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int]
        fn.restype=ct.c_int
        cls.dot=staticmethod(fn)

    def test_disjoint_groups_match_independent_dense_oracle(self):
        rng=np.random.default_rng(54511); c=4096
        cb=rng.standard_normal((256,4)).astype('f2').astype('f4')
        x=rng.standard_normal(c).astype('f4'); ids=np.array([0,2],dtype='u1')
        raw=[]; refs=[]
        for i in range(3):
            sc=rng.random(2*c).astype('<f2'); sc[0]=np.nextafter(np.float16(0),np.float16(1))
            body=sc.tobytes()+rng.integers(256,size=32*c,dtype='u1').tobytes(); raw.append(body)
            if i in ids: refs.append(decode_body(body,128,c,cb,0).astype('f8')@x.astype('f8'))
        p=np.frombuffer(b''.join(raw),'u1'); y=np.empty((2,128),'f4')
        def call(byte_count,width):
            return self.dot(p.ctypes.data,byte_count,3,width,ids.ctypes.data,len(ids),
                            cb.ctypes.data,x.ctypes.data,y.ctypes.data,1)
        self.assertEqual(call(len(p),c),0)
        self.assertLess(np.linalg.norm(y-refs)/np.linalg.norm(refs),2e-6)
        self.assertNotEqual(call(len(p)-1,c),0)
        self.assertNotEqual(call(len(p),c-1),0)
        for bad in ([2,0],[1,1],[0,3]):
            ids[:]=bad
            self.assertNotEqual(call(len(p),c),0)

    def test_reads_only_selected_authenticated_bodies_and_rejects_bad_scale(self):
        c=128; p=np.zeros((2,36*c),'u1'); p[1,:2]=[0,124]  # FP16 +inf
        cb=np.ones((256,4),'f4'); x=np.ones(c,'f4'); y=np.empty(128,'f4')
        ids=np.array([0],'u1')
        def project():
            return self.dot(p.ctypes.data,p.nbytes,2,c,ids.ctypes.data,1,cb.ctypes.data,
                            x.ctypes.data,y.ctypes.data,1)
        self.assertEqual(project(),0)
        np.testing.assert_array_equal(y,np.zeros_like(y))
        ids[:]=1
        self.assertNotEqual(project(),0)

    def test_reduction_uses_cuda_lane_order_not_left_to_right(self):
        c=128; p=np.frombuffer(np.ones(2*c,'<f2').tobytes()+bytes(32*c),'u1')
        cb=np.ones((256,4),'f4'); ids=np.array([0],'u1'); y=np.empty(128,'f4')
        x=np.zeros(c,'f4'); x[[0,4,8,12]]=[2**24,-2**24,1,1]
        self.assertEqual(self.dot(p.ctypes.data,len(p),1,c,ids.ctypes.data,1,cb.ctypes.data,
                                  x.ctypes.data,y.ctypes.data,1),0)
        np.testing.assert_array_equal(y,np.ones_like(y))
