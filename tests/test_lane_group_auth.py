"""Synthetic eight-packet groups; corrupt each independent proof, not just the payload."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from harpq.integrity import crc32c


class LaneAuthTest(unittest.TestCase):
    def test_native_group_rejects_crc_sha_dependency_and_extent_corruption(self):
        try:from harpq.lane_group_auth import GroupAuth
        except ModuleNotFoundError as exc:
            if exc.name!="harpq.lane_group_auth":raise
            from lane_group_auth import GroupAuth
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            so=os.environ.get("LANE_TEST_LIB")
            if not so:
                so=str(Path(tmp)/"lane.so")
                subprocess.run(["c++","-std=c++17","-O2","-shared","-fPIC",str(root/"native/src/lane_group_auth.cpp"),"-o",so],check=True)
            crc=C.CFUNCTYPE(C.c_uint32,C.c_void_p,C.c_size_t)(lambda p,n:crc32c(C.string_at(p,n)))
            def sha(p,n,out):
                C.memmove(out,hashlib.sha256(C.string_at(p,n)).digest(),32)
                return out
            sha=C.CFUNCTYPE(C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p)(sha)
            if os.environ.get("LANE_TEST_LIB"):
                # Real WSL providers; synthetic expected claims still come from independent Python.
                crc=C.CDLL(os.environ["C"]).hq_crc32c
                sha=C.CDLL("libcrypto.so.3").SHA256
            for workers in ((1,2) if os.environ.get("LANE_TEST_LIB") else (1,)):
                auth=GroupAuth(so,workers,crc,sha)
                base,mid,tail=[bytes([k+7])*n for k,n in enumerate((327680,139264,122880))]
                pins=[hashlib.sha256(x).digest() for x in (base,mid,tail)]
                cr=[crc32c(x) for x in (base,mid,tail)]
                ix=struct.pack("<II32s32s32s",*cr[:2],pins[0],pins[1],pins[0])*8
                tx=struct.pack("<I32s32s",cr[2],pins[2],pins[1])*8
                for k,body in enumerate((base,mid,tail)):
                    slab=bytearray(body*8)
                    auth.verify(k,slab,ix,tx,0)
                    auth.verify(k,slab,ix+ix,tx+tx,8)
                    slab[-1]^=1
                    with self.assertRaises(ValueError):auth.verify(k,slab,ix,tx,0)
                    slab[-1]^=1
                    with self.assertRaises(ValueError):auth.verify(k,slab[:-1],ix,tx,0)
                    # Corrupt only one claim, in the final (second worker's) packet.
                    where=[(False,72),(False,0 if k==0 else 4),(False,8 if k==0 else 40)] if k<2 else [
                        (False,72),(True,0),(True,4),(True,36)]
                    for tail_index,off in where:
                        idx=bytearray(tx if tail_index else ix);idx[7*(68 if tail_index else 104)+off]^=1
                        if k==0 and off==8:
                            idx[7*104+72]^=1  # keep parent link self-consistent: only SHA is now wrong
                        with self.assertRaises(ValueError):
                            auth.verify(k,slab,ix if tail_index else bytes(idx),bytes(idx) if tail_index else tx,0)
                    with self.assertRaises(ValueError):auth.verify(k,slab,ix,tx,8)


if __name__=="__main__":unittest.main()
