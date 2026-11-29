import unittest
import numpy as np

from harpq.k_fill import fit_offsets, encode_offset, decode_offset, screen_choice


class FractionalFillTests(unittest.TestCase):
    def test_fit_is_bounded_rowwise_least_squares_including_unexcited_row(self):
        np.testing.assert_array_equal(fit_offsets([5., 1., 0., -12.], [2., 3., 0., 4.]),
                                      np.array([1., 1/3, 0., -2.], dtype='<f2'))
        for cross,energy in [([1.],[0.]), ([0.],[-1.]), ([np.nan],[2.]), ([1.,1.],[1.])]:
            with self.assertRaises(ValueError): fit_offsets(cross,energy)

    def test_packet_binds_rows_and_prefix_and_checks_padding(self):
        v=np.linspace(-2,1,1024,dtype='<f2'); parent='af'*32; name='blk.0.attn_v.weight'
        raw=encode_offset(name,parent,v)
        self.assertEqual(len(raw),8192)
        np.testing.assert_array_equal(decode_offset(raw,name,parent,len(v)),v)
        for args in [(raw,name,'00'*32,len(v)),(raw,name,parent,2048),(raw,'blk.1.attn_v.weight',parent,len(v)),
                     (raw[:-1],name,parent,len(v)),(raw[:-1]+b'x',name,parent,len(v)),
                     (raw[:4100]+bytes([raw[4100]^1])+raw[4101:],name,parent,len(v))]:
            with self.assertRaises(ValueError): decode_offset(*args)

    def test_extra_transfer_must_earn_its_place(self):
        self.assertEqual(screen_choice(.003,-.002,.004,-.002,-.00001),'learned')
        self.assertEqual(screen_choice(.003,-.002,.004,-.002,0.),'half')
        self.assertEqual(screen_choice(.01,-.002,.004,-.002,.1),'learned')
        self.assertIsNone(screen_choice(.003,0.,.004,.001,-.1))

    def test_same_input_oracle_is_a_ceiling_not_a_deployed_prediction(self):
        from harpq.k_fill import error_budget
        # Two orthogonal tokens, only the first can be predicted by the slope.
        v=error_budget([5.,9.],[1.,0.],[1.,0.],[.25,0.])
        self.assertAlmostEqual(v['oracle'],1/14)
        self.assertAlmostEqual(v['learned'],(.5-.25**2)/14)
        self.assertAlmostEqual(v['half'],(-1.-.5**2)/14)
        with self.assertRaises(ValueError):error_budget([1.],[2.],[1.],[0.])
