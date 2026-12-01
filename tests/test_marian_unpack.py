import os
import unittest

import numpy as np


class MarianUnpackTests(unittest.TestCase):
    def test_independent_vectors_cover_every_byte_and_signed_lane(self):
        from harpq.marian_unpack import vectors
        codes, scales, gold = vectors()
        self.assertEqual((codes.dtype, scales.dtype, gold.dtype), (np.uint8, np.float32, np.float32))
        self.assertEqual((codes.shape, gold.shape), ((32768,), (256,512)))
        # 0xe4 = little-endian two-bit digits 0,1,-2,-1.
        for s in np.unique(scales.view('u4')):
            groups = (scales.reshape(-1,4)[:,0].view('u4')==s)
            self.assertEqual(len(np.unique(codes[groups])),256)
            scale = scales.reshape(-1,4)[groups][0,0]
            expected = (np.array([0,1,-2,-1],dtype='f4')*scale)*np.float32(.25)
            np.testing.assert_array_equal(gold.reshape(-1,4)[groups & (codes==228)][0].view('u4'),expected.view('u4'))
        self.assertIn(0x80000000, scales.view('u4'))

    def test_joint_gate_cannot_pool_away_a_lost_round_or_memory_increase(self):
        from harpq.marian_unpack import decision, periods
        self.assertEqual(periods(),(('eager',0),('fused',0),('folded',1),('folded',2),('fused',3),('eager',3)))
        v=dict(round_ratios=[.91,.92],ratio_ci95=[.89,.94],wide={'p95_ms':7},folded={'p95_ms':8})
        self.assertTrue(decision([v,v],[11,12,13,14],[11,11,13,14]))
        for change in (dict(round_ratios=[.91,.96]),dict(ratio_ci95=[.9,1]),dict(wide={'p95_ms':8.1})):
            self.assertFalse(decision([v,dict(v,**change)],[2]*4,[2]*4))
        self.assertFalse(decision([v,v],[2]*4,[2,2,3,2]))

    @unittest.skipUnless(os.environ.get('HARPQ_MARIAN_UNPACK_LIB'), 'requires the admitted single-GPU Marian CUDA operator')
    def test_actual_nondefault_cuda_stream_against_independent_bits(self):
        from harpq.marian_unpack import verify_device
        proof=verify_device(os.environ['HARPQ_MARIAN_UNPACK_LIB'])
        self.assertEqual(proof['values'],131072)
        self.assertTrue(proof['nondefault'])
