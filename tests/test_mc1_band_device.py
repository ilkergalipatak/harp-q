from pathlib import Path
import ctypes
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from harpq.mc1_band_device import leaf_wire
from harpq.mistral_cells import decode, encode

ROOT = Path(__file__).resolve().parents[1]


class BandDeviceWire(unittest.TestCase):
    def test_fallback_lookup_never_overrides_a_selected_upper(self):
        if not shutil.which('c++'):self.skipTest('requires C++17 for compact word address test')
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'indices'
            source=r'''#include "mc1_band_word.hpp"
int main(){
  for(int d:{3,4})for(int j=0;j<4;++j)for(unsigned sign=0;sign<2;++sign)
    for(unsigned q=0;q<8;++q)for(unsigned k=0;k<4;++k){
      unsigned s=2*j;
      mbl1::Word w{((sign<<1)|(q>>2))<<s,(q%4)<<s,k<<s,0,d-1};
      if(mbl1::fallback_index(w,d,j)!=int(d==3?q:8+4*q+k))return 1;
      w.depth=d;if(mbl1::fallback_index(w,d,j)!=-1)return 2;
    }
}'''
            subprocess.run(['c++','-std=c++17','-include','initializer_list','-I',str(ROOT/'native/src'),
                            '-x','c++','-','-o',str(exe)],input=source,text=True,check=True)
            subprocess.run([str(exe)],check=True)

    def test_compact_band_ids_and_no_leaf_fallback(self):
        spec = (256,256)
        a,b = bytes([3])*4096,bytes([4])*4096
        blob = leaf_wire({3:b,0:a},*spec)
        self.assertEqual(blob[4096:],a+b)
        lut = np.frombuffer(blob[:4096],'<i4')
        np.testing.assert_array_equal(lut[:4],[0,-1,-1,1])
        self.assertTrue((lut[4:]==-1).all())
        self.assertEqual(leaf_wire({},*spec),b'')
        for parts in ({-1:a},{4:b},{True:b},{0:b[:-1]}):
            with self.assertRaises(ValueError):leaf_wire(parts,*spec)

    def test_shared_packed_word_decoder_against_numpy_at_both_depths(self):
        if not shutil.which('c++'):self.skipTest('requires host C++17 compiler for shared CUDA arithmetic')
        with tempfile.TemporaryDirectory() as t:
            so=Path(t)/'host.so'
            subprocess.run(['c++','-std=c++17','-shared','-fPIC','-O2',
                            str(ROOT/'scripts/mc1_band_host.cpp'),'-o',str(so)],check=True)
            fn=ctypes.CDLL(str(so)).hq_mbl1_host_decode
            ptr=ctypes.c_void_p
            fn.argtypes=[ptr,ctypes.c_size_t,ptr,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,
                         ctypes.c_int,ctypes.c_int,ptr]
            fn.restype=ctypes.c_int
            rng=np.random.default_rng(815064)
            w=rng.normal(0,.05,(256,384)).astype('f4')
            w[:2]=0;w[2]=np.resize(np.array([-7.,7.,0.,-.5,1],dtype='f4'),384)
            p=[encode(row) for row in np.split(w,2)]
            for d in (3,4):
                base=b''.join(v[s] for s in range(d-1) for v in p)
                raw=np.frombuffer(b''.join(v[d-1] for v in p),'u1').reshape(256,6,16)
                full,low=[np.vstack([decode(v[:depth],384) for v in p]) for depth in (d,d-1)]
                for ix in ([],[0,2,5],list(range(6))):
                    leaf=leaf_wire({i:raw[:,i].tobytes() for i in ix},256,384)
                    expected=np.where(np.repeat(np.isin(np.arange(6),ix),64),full,low)
                    out=np.empty_like(w)
                    for r in range(256):
                        rc=fn(base,len(base),leaf,len(leaf),256,384,d,r,out[r].ctypes.data)
                        self.assertEqual(rc,0)
                    np.testing.assert_array_equal(out.view('u4'),expected.view('u4'))
                    self.assertNotEqual(fn(base,len(base)-1,leaf,len(leaf),256,384,d,0,out.ctypes.data),0)
                broken=bytearray(leaf);broken[:4]=int(2048).to_bytes(4,'little')
                self.assertNotEqual(fn(base,len(base),bytes(broken),len(leaf),256,384,d,0,out.ctypes.data),0)
