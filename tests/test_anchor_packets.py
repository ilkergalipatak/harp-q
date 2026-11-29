import hashlib
import unittest
import numpy as np

from harpq.anchor_packets import encode_stripe, decode_stripe, frame, unframe
from harpq.model_pilot import rtn4


class AnchorPacketTests(unittest.TestCase):
    def test_all_rtn_levels_and_zero_group(self):
        w = np.zeros((128,256), 'f4')
        w[:,:128] = np.resize(np.arange(-7,8),128)
        p = encode_stripe(w)
        self.assertEqual([len(x) for x in p], [8192+512,8192,8192,8192])
        np.testing.assert_array_equal(decode_stripe(p[:2],256), w)
        np.testing.assert_array_equal(decode_stripe(p,256), w)
        coarse = decode_stripe(p[:1],256)
        self.assertEqual(set(np.unique(coarse)), {-5,-1,0,1,5})
        self.assertTrue((coarse[:,128:] == 0).all())

    def test_reference_rtn_and_terminal_refinements(self):
        w = np.random.default_rng(883).normal(size=(128,384)).astype('f4')
        p = encode_stripe(w)
        self.assertEqual(encode_stripe(w),p)
        decoded = [decode_stripe(p[:i],384) for i in range(1,5)]
        np.testing.assert_array_equal(decoded[1], rtn4(w,128)[0])
        for a,b in zip(decoded[1:],decoded[2:]):
            self.assertTrue((abs(w-a)>=abs(w-b)).all())
        for bad in ([], p[1:2], [p[0],p[1][:-1]]):
            with self.assertRaises(ValueError): decode_stripe(bad,384)

    def test_packet_authenticates_identity_dependency_padding_and_payload(self):
        p = encode_stripe(np.ones((128,128),'f4'))
        parent = bytes(32)
        frames = []
        for i,body in enumerate(p):
            blob=frame('q',0,128,i,parent,body)
            self.assertEqual(len(blob)%4096,0)
            self.assertEqual(unframe(blob,'q',0,128,i,parent),body)
            frames.append(blob)
            parent=hashlib.sha256(blob).digest()
        blob=frames[1]; base=hashlib.sha256(frames[0]).digest()
        for name,row,stage,prev,data in [('k',0,1,base,blob),('q',128,1,base,blob),
                ('q',0,2,base,blob),('q',0,1,bytes(32),blob),('q',0,1,base,blob[:-1]),
                ('q',0,1,base,blob[:200]+bytes([blob[200]^1])+blob[201:]),
                ('q',0,1,base,blob[:-1]+b'X')]:
            with self.assertRaises(ValueError): unframe(data,name,row,128,stage,prev)
