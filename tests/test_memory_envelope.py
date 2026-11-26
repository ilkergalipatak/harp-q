import unittest
from harpq.memory_envelope import measured_intervals


class EnvelopeTests(unittest.TestCase):
    def test_second_stage_ram_requires_verified_compact_extents(self):
        from harpq.torch_projection import ProjectionSession
        for args in ({},{'compact_ram':True,'selective_base':True}):
            with self.assertRaisesRegex(ValueError,'second stage'):
                ProjectionSession(None,None,0,32768,second_ram=True,**args)

    def test_single_dense_pass_relaxes_alignment_and_per_packet_admission(self):
        from harpq.memory_envelope import dense_cache_floor
        r=dense_cache_floor(1000,100,200,711,768,909)
        self.assertEqual(r,dict(logical_floor=700,h2d_floor=900,
                               logical_headroom=11,aligned_headroom=68,h2d_headroom=9))
        self.assertEqual(dense_cache_floor(10,40,30,0,0,0)['logical_floor'],0)
        self.assertEqual(dense_cache_floor(10,0,10,0,0,10)['h2d_floor'],10)

    def test_impossible_dense_pass_counters_are_not_treated_as_savings(self):
        from harpq.memory_envelope import dense_cache_floor
        for stats in [(100,10,20,69,100,90),(100,10,20,75,74,95),(100,10,20,75,80,89),
                      (100,10,20,96,100,95),(100,10,20,70,76,96),(100,10,20,100,110,101),
                      (100,True,20,100,110,100)]:
            with self.subTest(stats=stats),self.assertRaises(ValueError):dense_cache_floor(*stats)

    def test_compact_prediction_uses_padded_lengths_gpu_first_and_fits_tail(self):
        from harpq.memory_envelope import base_hits
        shapes=[(130,4096),(129,4096),(100,4096),(63,4096)]
        self.assertEqual(base_hits(shapes,1,2,192,False),(shapes[:1],shapes[1:3],0))
        self.assertEqual(base_hits(shapes,1,2,192,True),(shapes[:1],shapes[1:2],192))
        self.assertEqual(base_hits(shapes,1,2,190,True),(shapes[:1],shapes[2:3],128))
        self.assertEqual(base_hits(shapes,1,2,128+64,True)[1],shapes[1:2])
        self.assertEqual(base_hits(shapes,2,0,192,True),(shapes[:2],shapes[2:],192))

    def test_reject_compact_without_selective_base_or_ram(self):
        from harpq.torch_projection import ProjectionSession
        for selective,ram in ((False,512),(True,0)):
            with self.assertRaisesRegex(ValueError,'compact RAM'):
                ProjectionSession(None,None,0,ram,selective_base=selective,compact_ram=True)

    def test_actual_io_and_each_decode_separated(self):
        events=[[i,t,10,20,30+5*i] for i,t in enumerate([4,2,0,1])]
        r=measured_intervals(events,[100,200,240,320,320],[0,2,0],10)
        self.assertEqual(r['decode_read_bytes'],[40,80,0])
        self.assertEqual(r['prefill_read_bytes'],100)
        self.assertEqual(r['launch_to_token_ns'],20)
        for ev,io,probe in [(events[:-1],[100]*5,[0,2,0]),(events,[3,2,4,5,8],[0,2,0]),
                            (events,[0]*5,[0,0,0]),([events[1]]*4,[0]*5,[0,2,0])]:
            with self.assertRaises(ValueError):measured_intervals(ev,io,probe,10)
