import unittest
import numpy as np
from harpq.v4_gram_up import metric, energy, refine_group


class GramUpTest(unittest.TestCase):
    def test_weighted_refinement_preserves_zero_and_beats_euclidean_assignment(self):
        cb=np.array([[1,0,0,0],[0,1,0,0]],'f4')
        x=np.array([[.55,.50,0,0],[.55,.50,0,0]],'f4')
        g=np.array([np.diag([1,10,1,1])]*2)
        sc,idx=refine_group(x,g,cb,.55,np.array([0,0]))
        self.assertEqual(idx.tolist(),[1,1]);self.assertEqual(float(sc),.5)
        self.assertLess(energy(x-sc*cb[idx],g),energy(x-.55*cb[[0,0]],g))
        s,z=refine_group(x*0,g,cb,0,np.array([0,0]))
        self.assertEqual(float(s),0);self.assertEqual(z.tolist(),[0,0])

    def test_metric_and_prediction_equal_damped_four_channel_second_moments(self):
        x=np.arange(40,dtype='f4').reshape(5,8)-17
        g=metric(x);raw=np.stack([x[:,i:i+4].T@x[:,i:i+4]/5 for i in (0,4)])
        np.testing.assert_allclose(g,.9*raw/raw.trace(axis1=1,axis2=2).mean()*4+.1*np.eye(4),rtol=2e-6)
        r=np.arange(8,dtype='f4').reshape(2,4)-3
        self.assertAlmostEqual(energy(r,g),sum(r[i].astype('f8')@g[i]@r[i] for i in (0,1)),places=10)
        for bad in (x[:,:7],np.zeros_like(x),np.full_like(x,np.inf)):
            with self.assertRaises(ValueError):metric(bad)
