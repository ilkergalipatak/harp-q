import unittest
import numpy as np
from harpq.granite_flat_control import encode,decode,geometry,checked
from harpq.granite_rtn_mixed import midpoint
from harpq.integrity import crc32c
from hashlib import sha256


class FlatImage(unittest.TestCase):
    def test_replay_binds_rank_to_precision_and_accounts_for_low_bits(self):
        from harpq.granite_flat_control import verify_call
        digest='3c'*32
        row=['l02_e05_output',6,1,557056,557056,digest]
        self.assertEqual(verify_call(row,2,5,3,'output','single',digest),row[2:5])
        for i,val in ((0,'l02_e06_output'),(1,8),(2,2),(3,425984),(4,425984),(5,'12'*32)):
            bad=row.copy();bad[i]=val
            with self.assertRaises(ValueError):verify_call(bad,2,5,3,'output','single',digest)
        with self.assertRaises(ValueError):verify_call(row,2,5,1,'output','single',digest)

    def test_signed_zero_midpoints_and_no_padding(self):
        rng=np.random.default_rng(31);w=rng.standard_normal((128,128)).astype('f4')
        w[0,:32]=0;w[0,16:32]=-0.;w[1,:6]=[-127,127,-1,1,0,-0.]
        for stored in (6,8):
            raw=encode(w,stored)
            self.assertEqual(len(raw),w.size//16+w.size*stored//8)
            for used in (6,8):
                if used>stored:
                    with self.assertRaises(ValueError):decode(raw,w.shape,stored,used)
                else:np.testing.assert_array_equal(decode(raw,w.shape,stored,used).view('u4'),
                                                    midpoint(w,used//2).view('u4'))

    def test_require_exact_image_and_integrity(self):
        raw=encode(np.ones((128,128),'f4'),6);rec=[len(raw),sha256(raw).hexdigest(),crc32c(raw)]
        checked(raw,rec,crc32c)
        with self.assertRaises(ValueError):checked(raw[:-1]+bytes([raw[-1]^1]),rec,crc32c)
        with self.assertRaises(ValueError):checked(raw,[*rec[:2],rec[2]^1],crc32c)
        with self.assertRaises(ValueError):decode(raw[:-1],(128,128),6,6)
        with self.assertRaises(ValueError):geometry((3,128),6)
