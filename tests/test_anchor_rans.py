import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest


class AnchorRans(unittest.TestCase):
    def test_all_contexts_and_missing_contexts_roundtrip_and_bad_child_fails(self):
        src=Path(__file__).resolve().parents[1]/'native/benchmarks/anchor_rans.cpp'
        with tempfile.TemporaryDirectory() as tmp:
            libpath=Path(tmp)/'coder.so'
            subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-shared','-fPIC',str(src),'-o',str(libpath)],check=True,capture_output=True)
            lib=C.CDLL(str(libpath))
            lib.hq_anchor_enc.argtypes=[C.c_char_p,C.c_size_t,C.c_void_p,C.c_size_t]
            lib.hq_anchor_dec.argtypes=[C.c_char_p,C.c_size_t,C.c_char_p,C.c_size_t,C.c_void_p]
            for q in (bytes(range(16))*502,bytes([7])*4097,bytes([0]),bytes([0,5,10,15])*2500):
                out=C.create_string_buffer(2*len(q)+64)
                n=lib.hq_anchor_enc(q,len(q),out,len(out));self.assertGreaterEqual(n,36)
                coded=out.raw[:n];high=bytes(v>>2 for v in q);rec=C.create_string_buffer(len(q))
                self.assertEqual(lib.hq_anchor_dec(high,len(q),coded,n,rec),0)
                self.assertEqual(rec.raw,q)
                self.assertNotEqual(lib.hq_anchor_dec(high,len(q),coded[:-1],n-1,rec),0)
                self.assertNotEqual(lib.hq_anchor_dec(high,len(q),bytes(n),n,rec),0)
