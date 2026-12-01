import unittest
import numpy as np
from harpq.anchor_packets import _encode_groups,decode_stripe
from harpq.mistral_gate_tail_table import histogram,fit_table,tails,reconstruct,add


class TailTable(unittest.TestCase):
    def test_conditioned_nesting_and_signed_byte_replay(self):
        rng=np.random.default_rng(71)
        w=rng.normal(0,3,(128,128)).astype('f4');w[0]=0
        s=np.ones(128,'<f2');s[0]=0;parts=_encode_groups(w,s)
        h=histogram();add(h,w,parts);t=fit_table(h)
        self.assertEqual(t.shape,(8,20));self.assertEqual(t.dtype,np.dtype('<f2'))
        self.assertEqual(t.nbytes,320);self.assertEqual(t.tobytes(),fit_table(h).tobytes())
        a,b=tails(w,parts,t);self.assertEqual(len(a),len(parts[2]))
        self.assertEqual(len(b),len(parts[3]))
        for d in (1,2):np.testing.assert_array_equal(reconstruct(parts[:d],128,t),decode_stripe(parts[:d],128))
        p=(*parts[:2],a,b);x=reconstruct(p[:3],128,t);y=reconstruct(p,128,t)
        self.assertTrue((x[0]==0).all() and (y[0]==0).all())
        # Enumerate all branch values independently for a signed example.
        for i,j in ((2,42),(3,0),(6,13)):
            sign=-1 if np.signbit(w[i,j]) else 1
            q=int(abs(decode_stripe(p[:2],128)[i,j]))
            centers=t[q,:4].astype('f4');parent=np.argmin(abs(abs(w[i,j])-centers))
            child=t[q,4+4*parent:8+4*parent].astype('f4')
            self.assertEqual(x[i,j],sign*centers[parent]);self.assertEqual(y[i,j],sign*child[np.argmin(abs(abs(w[i,j])-child))])
        w[3,0]=100.
        with self.assertRaises(ValueError):add(h,w,parts)
