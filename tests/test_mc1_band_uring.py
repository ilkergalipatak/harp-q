import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from harpq.mc1_band_file import fetch,publish


@unittest.skipUnless(os.environ.get('HARPQ_MBL1_URING_LIB'),
                     'needs explicit Linux io_uring library and a STATX_DIOALIGN-capable filesystem')
class BandUring(unittest.TestCase):
    def test_batches_have_exact_offsets_completions_and_no_gap_bytes(self):
        from harpq.mc1_band_uring import Ring
        with tempfile.TemporaryDirectory(dir=os.environ['HARPQ_DIRECT_IO_TEST_DIR']) as t:
            p=Path(t)/'test.mbl1';spec=('a',256,768,3,('1a'*32,)*3)
            rng=np.random.default_rng(819257);codes=rng.integers(256,size=(256,192),dtype='u1')
            pin=publish(p,spec,codes)
            ids=[0,1,4,6,9,10]
            ref=fetch(p,spec,pin,ids,direct=True)
            for depth in (1,2,64):
                with Ring(os.environ['HARPQ_MBL1_URING_LIB'],depth) as q:
                    got=fetch(p,spec,pin,ids,direct=True,read_many=q.read)
                    self.assertEqual(got,ref)
                    self.assertEqual(q.last['trace'],[[o,b,b] for o,b in ref[1][1:]])
                    self.assertEqual(q.last['sqes'],4)
                    self.assertEqual(q.last['cqes'],4)
                    self.assertEqual(q.last['bytes'],6*4096)
                    self.assertGreaterEqual(q.last['submit_calls'],(4+depth-1)//depth)
                    self.assertLessEqual(q.last['max_batch'],depth)
                    with p.open('rb') as f:
                        with self.assertRaises(OSError):q.read(f.fileno(),ref[1][1:])
                    self.assertIsNone(q.last)
            with p.open('r+b') as f:
                f.seek(12288+4*4096);f.write(b'changed!')
            with Ring(os.environ['HARPQ_MBL1_URING_LIB'],64) as q:
                with self.assertRaises(ValueError):fetch(p,spec,pin,ids,direct=True,read_many=q.read)
                self.assertEqual(fetch(p,spec,pin,[0],direct=True,read_many=q.read)[0][0],ref[0][0])
                self.assertEqual(fetch(p.with_name('absent'),spec,pin,[4],direct=True,read_many=q.read),({},[]))
