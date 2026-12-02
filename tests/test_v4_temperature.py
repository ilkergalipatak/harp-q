import tempfile
import unittest
from pathlib import Path
import numpy as np
from harpq.v4_temperature import append_logits, curves, choose, oracle_floor, assess, BETAS


class TemperatureTest(unittest.TestCase):
    def test_grid_nll_stable_shift_and_reference(self):
        z=np.array([[1000,999,998],[-4,2,3]],'f4');y=np.array([2,1])
        n,c=curves(z,y); want=[sum(np.logaddexp.reduce(b*(row-row[t]).astype('f8')) for row,t in zip(z,y))/2 for b in BETAS]
        np.testing.assert_allclose(n,want,rtol=0,atol=1e-12);self.assertEqual(c,0)
        np.testing.assert_array_equal(n,curves(z+16,y)[0])
        for bad in ([-1,1],[3,1],[0.9,1]):
            with self.assertRaises(ValueError):curves(z,np.array(bad))

    def test_fit_ties_and_convex_floor(self):
        self.assertEqual(BETAS[choose(np.ones((3,len(BETAS))))],1)
        v=.142+(BETAS-1.015)**2
        floor,unbounded=oracle_floor(v);self.assertTrue(unbounded)
        self.assertLessEqual(floor,.142);self.assertLessEqual(.142,min(v))
        floor,unbounded=oracle_floor(BETAS.copy());self.assertFalse(unbounded)
        self.assertLessEqual(floor,BETAS[0])

    def test_holdout_does_not_select_temperatures_or_treat_tokens_as_windows(self):
        rows=np.tile(.142+(BETAS-1.015)**2,(32,1))
        q=rows+.10
        doc=assess(rows,q,(0,len(BETAS)-1),np.full((2,32),24))
        self.assertEqual(doc['beta'],[.75,1.25]);self.assertEqual(doc['correct_rate'],[.5,.5])
        self.assertEqual(doc['windows'],32);self.assertTrue(doc['external_pass'])
        with self.assertRaises(ValueError):assess(rows[:16],q,(0,0),np.zeros((2,32)))

    def test_export_preserves_full_vocab_and_rejects_offset_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'out';x=np.arange(12,dtype='<f4').reshape(2,2,3)
            with self.assertRaises(ValueError):append_logits(p,2,x,2,3)
            append_logits(p,0,x,2,3)
            with self.assertRaises(FileExistsError):append_logits(p,0,x,2,3)
            with self.assertRaises(ValueError):append_logits(p,1,x,2,3)
            append_logits(p,2,x+1,2,3)
            self.assertEqual(p.read_bytes(),x.tobytes()+(x+1).tobytes())
