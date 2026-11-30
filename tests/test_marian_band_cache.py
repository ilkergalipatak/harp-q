import unittest

from harpq.marian_band_cache import sources, traffic


class MarianBandCacheTests(unittest.TestCase):
    def test_reuse_distance_is_per_layer_and_per_sentence(self):
        # Layer zero sees A,A,B,A,C,B,A. All five other layers always choose A.
        bands = b''.join(bytes([b,0,0,0,0,0]) for b in (0,0,1,0,2,1,0))
        narrow = sources(bands,1,2)
        self.assertEqual(list(narrow[::6]),[0,2,0,1,0,0,0])
        self.assertEqual(list(narrow[1::6]),[0,2,2,2,2,2,2])
        self.assertEqual(list(sources(bands,2,4)[::6]),[0,2,0,2,0,1,1])
        self.assertEqual(sources(bands[:6],1,2)*2,b'\0'*12)
        self.assertEqual(sources(bands,0,0),b'\0'*42)

    def test_account_only_the_bytes_that_cross_each_boundary(self):
        self.assertEqual(traffic(bytes([0,1,2,2])),
                         dict(file=40960,h2d=65536,reads=1,copies=2,hits_gpu=2,hits_ram=1))
        for trace,g,h in ((b'',1,2),(b'\1',1,2),(bytes([8])*6,1,2),(bytes(6),2,1),
                          (bytes(6),1,4),(bytes(6),True,2)):
            with self.assertRaises(ValueError):sources(trace,g,h)
        with self.assertRaises(ValueError):traffic(b'\x03')
