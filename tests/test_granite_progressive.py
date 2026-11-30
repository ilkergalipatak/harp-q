from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from harpq.anchor_native import CompactReader
from harpq.anchor_packets import decode_stripe, length
from harpq.granite_progressive import dense_weight, verify_traffic, quality_delta, write_matrix


class GraniteProgressiveTests(unittest.TestCase):
    def test_no_equal_byte_expert_substitution_or_hidden_stage(self):
        live=[list(range(8))];one=[[[e,2,2*(8*36864),8*(34816+32768)] for e in live[0]]]
        other=[[[e,2,2*(8*20480),8*(17408+16384)] for e in live[0]]]
        rows=[[one,other] for _ in range(24)]
        self.assertEqual(verify_traffic([live]*24,rows,2,1),[176160768,155713536])
        one[0][0][0]=31
        with self.assertRaises(ValueError):verify_traffic([live]*24,rows,2,1)

    def test_paired_bound_on_constant_window_difference(self):
        a=np.full((128,64),1.02);b=np.ones_like(a)
        q=quality_delta(a,b)
        self.assertAlmostEqual(q["upper95_ratio"],np.exp(.02))
        self.assertFalse(q["pass_1pct"])
        with self.assertRaises(ValueError):quality_delta(a[1:],b)

    def test_four_nested_prefixes_from_direct_layout_match_independent_oracle(self):
        rng=np.random.default_rng(620413)
        w=rng.normal(size=(256,512)).astype("f4");w[0,:128]=0
        with TemporaryDirectory() as d:
            root=Path(d);meta=write_matrix(root,"l00_e00_in",w)
            reader=CompactReader(root,{"l00_e00_in":meta},direct=False)
            tmp=np.empty(reader.max_payload,dtype="u1")
            for depth in range(1,5):
                got,physical,used=reader.load("l00_e00_in",depth,tmp)
                self.assertEqual((got,physical),(depth,sum(meta["size"][:depth])))
                stages=[];off=0
                for s in range(depth):
                    count=2*length(512,s)
                    stages.append(tmp[off:off+count].reshape(2,-1));off+=count
                self.assertEqual(off,used)
                mat=np.vstack([decode_stripe([bytes(v[i]) for v in stages],512) for i in (0,1)])
                np.testing.assert_array_equal(mat,dense_weight(w,depth))
            (root/"l00_e00_in.2").unlink()
            self.assertEqual(reader.load("l00_e00_in",4,tmp)[0],2)
            (root/"l00_e00_in.0").unlink()
            with self.assertRaises(FileNotFoundError):reader.load("l00_e00_in",4,tmp)
