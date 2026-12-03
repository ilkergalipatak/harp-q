import unittest


class PrefillOwnershipTest(unittest.TestCase):
    def test_first_two_scalars_use_registered_q4_or_signed_q6_block(self):
        from harpq.prefill_ownership import first_fp32
        import struct
        q=bytearray(144);q[:4]=struct.pack('<ee',.5,2);q[4]=2;q[8]=3;q[16:18]=bytes((0xAF,0xF1))
        self.assertEqual(first_fp32(q,'Q4_K'),struct.pack('<ff',9,-5))
        q=bytearray(210);q[208:]=struct.pack('<e',.5);q[192]=254
        q[:2]=bytes((0xAF,0xF1));q[128:130]=bytes((2,1))
        self.assertEqual(first_fp32(q,'Q6_K'),struct.pack('<ff',-15,15))
        for data,kind in ((q[:-1],'Q6_K'),(q,'Q8_0')):
            with self.assertRaises(ValueError):first_fp32(data,kind)

    def test_post_read_requires_one_actual_consumer_after_emit_before_overwrite(self):
        from harpq.prefill_ownership import post_copy
        ok=[(60,64,8,'other_copy')]
        self.assertEqual(post_copy(ok,55,57,65),64)
        for bad in ([],ok*2,[(54,62,8,'other_copy')],[(60,66,8,'other_copy')],
                    [(60,64,8,'h2d')],[(60,64,4,'other_copy')],
                    [(56,57,0,'linear'),*ok]):
            with self.assertRaises(ValueError):post_copy(bad,55,57,65)

    def test_only_a_complete_physical_chain_inside_the_lease_counts(self):
        from harpq.prefill_ownership import chain
        h2d=[(22,24,60,'h2d'),(25,29,40,'h2d')]
        other=[(32,33,32,'other_copy'),(34,35,32,'other_copy'),(37,39,0,'emit')]
        def check(events):return chain(events,20,31,36,40,100)
        self.assertEqual(check(h2d+other), (22,29,39))
        for events in (h2d+other[:2],h2d+other[1:],h2d[1:]+other,
                       h2d+[other[0],other[0],other[2]],h2d+other+other[-1:],
                       [(19,24,60,'h2d'),h2d[1],*other],
                       [h2d[0],(23,29,40,'h2d'),*other],
                       h2d+other[:2]+[(38,41,0,'emit')]):
            with self.subTest(events=events),self.assertRaises(ValueError):check(events)
