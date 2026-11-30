import unittest
import numpy as np
from harpq.qpredict import price, add_prior, pca_rows, summarize, page_runs


class ConditionalPages(unittest.TestCase):
    def test_coalesced_runs_and_reuse_reset_at_window_edges(self):
        idx=np.array([[[3,2,6],[2,5,6]],[[1,2,7],[1,2,3]]])
        stats=page_runs(idx,8)
        self.assertEqual(stats,dict(pages=12,extents=7,adjacent_pairs=2,reused=4))
        with self.assertRaises(ValueError):page_runs(idx*0,8)

    def test_fp16_two_factors_and_fp32_remaining_variance_priced_before_reads(self):
        mem,cold,warm=price(4096,14336,32)
        self.assertEqual(mem,32*(4096+14336)*2+14336*4+4)
        self.assertEqual(warm,924)
        self.assertLessEqual(cold*4096+((mem+4095)//4096)*4096,warm*4096)
        self.assertEqual(cold,621)

    def test_uncentered_energy_basis_and_canonical_sign(self):
        x=np.array([[1.,9,0],[-1.,9,0],[0,9,0],[0,9,0]])
        v=pca_rows(x,1)
        np.testing.assert_allclose(v,[[0,1,0]],atol=1e-7)
        with self.assertRaises(ValueError):pca_rows(x,4)

    def test_prior_coordinates_come_from_verified_panel(self):
        with self.assertRaises(ValueError):add_prior(None, {}, [])

    def test_aggregate_energy_not_mean_of_window_ratios(self):
        rows=[[1,.5,1,.6],[9,5.4,9,4.5]]
        arms={k:np.array(rows) for k in ("predict","cold","static","gate","moment","oracle")}
        arms["gate"]=arms["static"]=np.array([[1,.25,1,.7],[9,2,9,6]])
        res=summarize(arms)
        self.assertAlmostEqual(res["hidden"]["predict"],.59)
        self.assertTrue(res["pass_warm"])
