import ctypes as ct
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

@unittest.skipUnless(sys.platform.startswith("linux"),"Linux native AIO + O_DIRECT required")
class LeafQueueTests(unittest.TestCase):
    def test_only_requested_pages_arrive_in_order_after_all_completions(self):
        from harpq.leaf_queue import LeafQueue
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"q.so";src=Path(__file__).resolve().parents[1]/"native/src/leaf_aio_linux.cpp"
            subprocess.run(["c++","-std=c++17","-O2","-shared","-fPIC",str(src),"-o",str(path)],check=True)
            file=Path(tmp)/"pages";file.write_bytes(b"".join(bytes([j])*4096 for j in range(32)))
            fd=os.open(file,os.O_RDONLY|os.O_DIRECT)
            try:
                with LeafQueue(path,2) as q,mmap.mmap(-1,6*4096) as buf:
                    a=np.frombuffer(buf,"u1")
                    ids=np.array([0,2,3,17,20,31],"i8")
                    try:
                        ext,sub,peak,total,completed=q.read(fd,a,ids,32)
                        self.assertEqual((ext,completed,total),(5,5,6*4096))
                        self.assertTrue(1<=peak<=2 and 3<=sub<=5)
                        for j,i in enumerate(ids):self.assertEqual(bytes(a[j*4096:(j+1)*4096]),bytes([i])*4096)
                        for idx in ([0,2,2,17,20,31],[0,2,3,17,22,21],[0,2,3,17,20,32]):
                            with self.assertRaises(ValueError):q.read(fd,a,np.array(idx,"i8"),32)
                        with file.open("rb") as buffered:
                            with self.assertRaises(OSError):q.read(buffered.fileno(),a,ids,32)
                        with self.assertRaises((ValueError,OSError)):q.read(fd,a[:-1],ids,32)
                    finally:del a
            finally:os.close(fd)
