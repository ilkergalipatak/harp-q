import itertools
import unittest

import numpy as np

from harpq.group_balance import balance_codes, balanced_w4
from harpq.quantization import dequantize_prefix, quantize_progressive, unpack_2bit


class GroupBalanceTests(unittest.TestCase):
    def test_multiple_tiles_map_scales_to_the_right_input_rows(self):
        w=np.random.default_rng(19).normal(size=(256,384)).astype('f4')
        q=quantize_progressive(w)
        new,changed=balanced_w4(w,q)
        self.assertEqual(new.stage_count,2)
        self.assertIs(new.stages[0],q.stages[0])
        np.testing.assert_array_equal(new.stages[1].scales,q.stages[1].scales)
        self.assertEqual(new.payload_bytes,sum(s.payload_bytes for s in q.stages[:2]))
        before=dequantize_prefix(q,2)
        after=dequantize_prefix(new,2)
        self.assertEqual(changed,np.count_nonzero(before!=after))
        self.assertGreater(changed,0)
        for lo in (0,127,128,255):
            for col in range(3):
                idx=slice(128*col,128*(col+1))
                c=unpack_2bit(q.stages[1].packed_codes,w.size).reshape(w.shape)[lo:lo+1,idx]
                scale=float(q.stages[1].scales[lo//128,col,lo%128,0])
                expect=balance_codes((w-before)[lo:lo+1,idx],c,np.array([[scale]]))
                np.testing.assert_array_equal(after[lo,idx],before[lo,idx]+(expect-c)[0]*np.float32(scale))

    def test_legal_moves_minimize_sum_error_then_squared_error(self):
        rng = np.random.default_rng(714)
        for _ in range(20):
            c = rng.integers(-2, 2, (1, 6), dtype=np.int8)
            # Includes saturation, both directions and fractional offsets.
            # Dyadic errors keep equivalent group sums exactly equal in the brute-force oracle.
            err = rng.integers(-512, 513, (1, 6))/256 + 1/2048
            got = balance_codes(err, c, np.array([[.5]]))[0]
            direction = int(np.sign(err.sum()))
            def loss(moves):
                e = err[0] - .5 * (moves - c[0])
                return abs(e.sum()), e @ e
            options = [c[0] + direction*np.array(bits) for bits in itertools.product((0, 1), repeat=6)]
            options = [v for v in options if np.all((-2 <= v) & (v <= 1))]
            np.testing.assert_allclose(loss(got), min(map(loss, options)), atol=1e-12)

    def test_ties_limits_zero_scale_and_immutability(self):
        c = np.array([[0,0,0,0], [1,1,1,1], [-2,-2,0,0], [0,0,0,0]], dtype='i1')
        e = np.array([[.375]*4, [5.]*4, [-4.]*4, [2.]*4])
        orig = c.copy()
        got = balance_codes(e,c,np.array([[1.],[1.],[1.],[0.]]))
        np.testing.assert_array_equal(got, [[1,1,0,0],[1,1,1,1],[-2,-2,-1,-1],[0]*4])
        np.testing.assert_array_equal(orig,c)

    def test_invalid_scales_codes_errors_or_groups_fail(self):
        c=np.zeros((1,4),dtype='i1'); e=np.zeros_like(c,dtype='f4'); s=np.ones((1,1))
        for case in [(e,c,s*-1),(e+np.nan,c,s),(e,c+3,s),(e,c,s.ravel()),(e,c.astype(float),s)]:
            with self.subTest(), self.assertRaises(ValueError):balance_codes(*case)
