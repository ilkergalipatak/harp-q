import unittest
import numpy as np
from harpq.w4_confirmation import nearest_start, occurs, confirmation_gate, restore_order, check_native


class ConfirmationTests(unittest.TestCase):
    def test_panels_are_interleaved_not_concatenated(self):
        x=np.broadcast_to(np.arange(128)[:,None],(128,64))
        np.testing.assert_array_equal(restore_order([x[j::4] for j in range(4)]),x)
        with self.assertRaises(ValueError):restore_order([x[:31]]*4)

    def test_prefill_and_decode_have_separate_full_packet_and_logit_evidence(self):
        io=dict(requests=23552,chunks=23552,ssd_physical=3795845120,weight_h2d=3708235776,ram_hits=0,gpu_hits=0)
        r=dict(calls=224,kv_bytes=1048576,io=io,decode=dict(calls=224,kv_bytes=1310720,io=dict(io)))
        x=np.arange(5*32000,dtype='f4').reshape(1,5,32000)
        self.assertEqual(check_native(r,x,x.copy(),io),[0.,0.])
        y=x.copy();y[0,4,0]=1e9
        with self.assertRaises(ValueError):check_native(r,x,y,io)
        r['decode']['io']['requests']-=1
        with self.assertRaises(ValueError):check_native(r,x,x,io)

    def test_exact_gap_both_sides_and_deterministic_tie(self):
        # midpoint start is 118; both legal nearest starts are 118 +/- 100.
        self.assertEqual(nearest_start(0,300,[(147,154)]),18)
        self.assertEqual(nearest_start(0,300,[(0,54)]),118)
        self.assertEqual(nearest_start(0,300,[(0,55)]),119)
        with self.assertRaises(ValueError):nearest_start(0,300,[(0,300)])

    def test_content_check_includes_last_possible_start_and_checks_interior(self):
        stream=np.arange(100)
        self.assertTrue(occurs(stream,stream[-65:]))
        copy=stream[-65:].copy();copy[38]+=1
        self.assertFalse(occurs(stream,copy))

    def test_cluster_bootstrap_preserves_text_order_and_strict_wins(self):
        a=np.full((128,64),2.)
        b=a.copy();b[:96]-=.2
        r=confirmation_gate(a,b)
        self.assertEqual(r['wins'],96);self.assertTrue(r['pass'])
        self.assertAlmostEqual(r['mean_delta'],-.15)
        self.assertEqual(len(r['blocks']),32)
        self.assertTrue(np.allclose(r['blocks'][:24],-.2))
        self.assertTrue(np.allclose(r['blocks'][24:],0.))
        b[95]=a[95]
        self.assertFalse(confirmation_gate(a,b)['pass'])
        with self.assertRaises(ValueError):confirmation_gate(a[:32],b[:32])
