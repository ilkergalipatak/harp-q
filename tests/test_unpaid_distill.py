import unittest
import numpy as np
from harpq.unpaid_distill import encode,decode,fit_choice,gate,GRID


class Distill(unittest.TestCase):
    def test_visible_next_token_panel_excludes_first_16_and_unseen_65th(self):
        from harpq.unpaid_distill import paired_nll
        b=np.full((16,47),2.);y=b.copy();y[0,:]=1
        r=paired_nll(y,b)
        self.assertEqual(r['histories'],16);self.assertEqual(r['tokens'],752)
        self.assertAlmostEqual(r['mean_nats'],-1/16)
        with self.assertRaises(ValueError):paired_nll(np.ones((16,48)),np.ones((16,48)))

    def test_records_bind_coordinates_parent_and_fit_real_frame(self):
        b=np.ones((64,8),'<f2');c=np.full((128,8),.25,'<f2');parent=bytes(range(32))
        for j in (0,63,64,111):
            rec=encode(31,j,parent,b if j<64 else None,c)
            self.assertLessEqual(len(rec),3944)
            y,z=decode(rec,31,j,parent)
            self.assertTrue((b==y).all() if j<64 else y is None)
            np.testing.assert_array_equal(z,c)
            for v,i,k,h in ((rec+b'x',31,j,parent),(rec,30,j,parent),(rec,31,j^1,parent),(rec,31,j,bytes(32))):
                with self.assertRaises(ValueError):decode(v,i,k,h)

    def test_stable_fit_and_no_advance_on_validation_regression(self):
        costs={k:np.full(16,.3) for k in GRID}; costs['local']*=.5
        self.assertEqual(fit_choice(costs),'local')
        costs['0011']*=.25
        self.assertEqual(fit_choice(costs),'0011')
        baseline=np.linspace(.1,.3,16);local=baseline*.98
        self.assertTrue(gate(baseline,local,baseline*.90)['advance'])
        self.assertFalse(gate(baseline,local,baseline*.99)['advance'])
        bad=baseline*.90;bad[:8]=baseline[:8]*1.01
        self.assertFalse(gate(baseline,local,bad)['advance'])
