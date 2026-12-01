import ctypes
import random
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path


class BaseInflate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root=Path(__file__).resolve().parents[1];lib=Path(cls.temp.name)/'decode.so'
        subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',
                        str(root/'native/tests/base_inflate_cpu.cpp'),'-o',str(lib)],check=True)
        cls.decode=ctypes.CDLL(str(lib)).base_inflate
        cls.decode.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int]
        cls.decode.restype=ctypes.c_int

    def test_stored_fixed_dynamic_and_maximum_length_overlap(self):
        data=(b'harp-q'*11000)[:65536]
        for level,strategy,kind in [(0,zlib.Z_DEFAULT_STRATEGY,0),(1,zlib.Z_FIXED,1),(1,zlib.Z_DEFAULT_STRATEGY,2)]:
            obj=zlib.compressobj(level,zlib.DEFLATED,15,8,strategy)
            wire=obj.compress(data)+obj.flush()
            self.assertEqual((wire[2]>>1)&3,kind)
            out=ctypes.create_string_buffer(len(data))
            self.assertEqual(self.decode(wire,len(wire),out,len(data)),1)
            self.assertEqual(out.raw,data)

    def test_window_bound_truncation_adler_and_wrong_output_length(self):
        data=random.Random(42).randbytes(3000)*2
        wire=zlib.compress(data,1)
        out=ctypes.create_string_buffer(6001)
        for w,n in [(wire[:-1],6000),(wire+b'x',6000),(wire,5999),(wire,6001),
                    (wire[:-1]+bytes([wire[-1]^1]),6000),(b'xx'+wire[2:],6000)]:
            self.assertEqual(self.decode(w,len(w),out,n),0)
