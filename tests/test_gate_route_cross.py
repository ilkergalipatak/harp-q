from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np


class GateCross(unittest.TestCase):
    def test_turnover_counts_substitutions_not_rank_edits_and_keeps_denominator(self):
        from harpq.gate_route_cross import turnover
        a=np.array([[4,2,1],[1,2,3],[2,3,4],[3,2,1]],'u2')
        b=np.array([[4,2,1],[3,2,1],[5,3,4],[4,5,6]],'u2')
        r=turnover(a,b,7)
        self.assertEqual((r['unchanged'],r['order_only'],r['set_changed'],r['replaced']),(1,1,2,4))
        self.assertEqual(r['hist'],[2,1,0,1])
        with self.assertRaises(ValueError):turnover(a,b*0,7)

    def test_natural_capture_must_match_source_and_forcing_uses_donor_not_recipient(self):
        from harpq.gate_route_cross import RouteTape
        ranks=np.broadcast_to(np.arange(59),(64,64,59))
        pins=[sha256(ranks.astype('<u2').tobytes()).hexdigest()]*32
        with TemporaryDirectory() as t:
            path=Path(t)
            tape=RouteTape(path,pins,True)
            with self.assertRaises(ValueError):tape(0,ranks+1)
            self.assertIsNone(tape(0,ranks))
            with self.assertRaises(ValueError):tape(0,ranks)
            forced=RouteTape(path,pins,False)
            np.testing.assert_array_equal(forced(0,ranks+1),ranks)
            (path/'layer-0.bin').write_bytes(b'bad')
            with self.assertRaises(ValueError):RouteTape(path,pins,False)(0,ranks)

    def test_two_factor_phase_effects_and_paired_difference(self):
        from harpq.gate_route_cross import effects
        a=np.ones((64,64));b=a.copy();c=a.copy();d=a.copy()
        b[:,16:]+=4;c[:,16:]+=1;d[:,16:]+=7
        s=effects(a,b,c,d)
        self.assertEqual(s['suffix']['weight_average']['mean'],5)
        self.assertEqual(s['suffix']['route_average']['mean'],2)
        self.assertEqual(s['suffix']['interaction']['mean'],2)
        self.assertEqual(s['suffix']['weight_minus_route']['ci95'],[3,3])
        self.assertEqual(s['prefill']['weight_minus_route']['ci95'],[0,0])
        with self.assertRaises(ValueError):effects(a,b,c,d[:,:48])
