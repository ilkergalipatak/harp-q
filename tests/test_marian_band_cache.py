import unittest

from harpq.marian_band_cache import sources, traffic, BandResidence, CODE, FRAME_PAIR, receipt


class MarianBandCacheTests(unittest.TestCase):
    def test_real_hqra_disk_miss_ram_promotion_and_gpu_hit_return_same_verified_bytes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import numpy as np
        from harpq.marian_bands import pack_fc2, StageBands
        w=np.random.default_rng(620428).normal(size=(512,2048)).astype("f4")
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            reader=StageBands(root,0,pack_fc2(root,0,w),direct=False)
            host=[None,None]; device=[None]; c=BandResidence(1,2)
            def upload(h,g):
                device[g]=host[h];return len(device[g])
            def get(b):return c.resolve(b,reader.fetch,host.__setitem__,upload)
            a=reader.fetch(4)[0];z=reader.fetch(6)[0]
            self.assertNotEqual(a,z)
            for b,s,want in ((4,0,a),(6,0,z),(4,1,a),(4,2,a)):
                g,ev=get(b);self.assertEqual((ev[0],device[g]),(s,want))
            with (root/"fc2_0.2").open("r+b") as f:f.write(b"!")
            with self.assertRaises(ValueError):get(0)
            (root/"fc2_0.2").unlink()
            self.assertEqual(get(0),(None,[3,-1,0,0]))
            # A previously authenticated, still-resident band remains usable.
            self.assertEqual(get(4)[1][0],2)
            c.reset();self.assertEqual(get(4),(None,[3,-1,0,0]))
    def test_receipt_pins_call_site_extent_and_copy_counts_not_just_sum(self):
        bands=bytes([0,1,2,3,4,5])
        measured=[[0,b*FRAME_PAIR,FRAME_PAIR,CODE] for b in bands]
        r=receipt(bands,measured)
        self.assertEqual(r["sources"],"00"*6)
        self.assertEqual(r["file_h2d"],[245760,196608])
        for i,delta in ((0,1),(1,FRAME_PAIR),(2,-4096),(3,-1)):
            bad=[a.copy() for a in measured];bad[2][i]+=delta
            with self.assertRaises(ValueError):receipt(bands,bad)
        with self.assertRaises(ValueError):receipt(bands,measured[1:])
    def test_physical_slot_payloads_match_independent_distance_for_every_request(self):
        import random
        rng=random.Random(620427)
        for g,h in ((1,2),(2,4)):
            cache=BandResidence(g,h); host=[None]*h; device=[None]*g
            for _ in range(2):
                cache.reset(); trace=bytes(rng.randrange(8) for _ in range(300))
                expected=sources(b''.join(bytes([b])*6 for b in trace),g,h)[::6]
                loads=[];copies=[]
                def load(b):
                    loads.append(b); return bytes([b])*CODE,[(b*FRAME_PAIR,FRAME_PAIR)]
                def upload(a,z):
                    copies.append(z); device[z]=bytes(host[a]); return len(device[z])
                for b,s in zip(trace,expected,strict=True):
                    slot,event=cache.resolve(b,load,host.__setitem__,upload)
                    self.assertEqual(event,[s,b*FRAME_PAIR if s==0 else -1,
                                            FRAME_PAIR if s==0 else 0,0 if s==2 else CODE])
                    self.assertEqual(device[slot],bytes([b])*CODE)
                self.assertEqual(len(loads),expected.count(0));self.assertEqual(len(copies),len(trace)-expected.count(2))

    def test_missing_corrupt_and_failed_transfer_cannot_publish_stale_tags(self):
        c=BandResidence(1,2); write=lambda *_:None; copy=lambda *_:CODE
        good=lambda b:(bytes([b])*CODE,[(b*FRAME_PAIR,FRAME_PAIR)])
        self.assertEqual(c.resolve(0,good,write,copy)[1][0],0)
        for _ in range(2):
            self.assertEqual(c.resolve(1,lambda _:(None,[]),write,copy),(None,[3,-1,0,0]))
        with self.assertRaises(ValueError):c.resolve(1,lambda _:(b"short",[]),write,copy)
        self.assertEqual(c.resolve(0,good,write,copy)[1][0],2)
        with self.assertRaises(ValueError):c.resolve(1,good,write,lambda *_:CODE-1)
        self.assertEqual(c.resolve(0,good,write,copy)[1][0],0)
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
