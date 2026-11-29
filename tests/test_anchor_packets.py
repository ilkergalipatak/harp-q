import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from harpq.anchor_packets import encode_stripe, decode_stripe, frame, unframe, read_matrix, paired_gate
from harpq.model_pilot import rtn4


class AnchorPacketTests(unittest.TestCase):
    def test_matrix_reader_keeps_base_on_absent_optional_but_not_on_corruption(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            bodies=encode_stripe(np.ones((128,128),'f4')); prev=bytes(32); hashes=[]; sizes=[]
            for i,body in enumerate(bodies):
                b=frame('q',0,128,i,prev,body); prev=hashlib.sha256(b).digest()
                hashes.append(prev.hex()); sizes.append(len(b)); (d/f'q.{i}').write_bytes(b)
            meta=dict(shape=[128,128],size=sizes,sha=hashes)
            got=list(read_matrix(d,'q',meta,2))
            self.assertEqual(got,[(0,bodies[:2],sum(sizes[:2]))])
            (d/'q.1').unlink()
            self.assertEqual(list(read_matrix(d,'q',meta,4)),[(0,bodies[:1],sizes[0])])
            (d/'q.1').write_bytes(bytes(sizes[1]))
            with self.assertRaises(ValueError): list(read_matrix(d,'q',meta,4))
            (d/'q.0').unlink()
            with self.assertRaises(FileNotFoundError): list(read_matrix(d,'q',meta,4))

    def test_paired_gate_includes_uncertainty_of_text_pairs(self):
        ref=np.full(64,3.)
        self.assertTrue(paired_gate(ref+.004,ref)['within_one_percent'])
        self.assertFalse(paired_gate(ref+.02,ref)['within_one_percent'])
        self.assertFalse(paired_gate(ref+np.repeat([-.12,.12],32),ref)['within_one_percent'])
        with self.assertRaises(ValueError): paired_gate(ref[:-1],ref)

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
