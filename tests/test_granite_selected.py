import unittest
import numpy as np
from harpq.granite_selected import counts_from_routes, refine, check_io, budget, replay_choices, clock_cells


class SelectedExpertTests(unittest.TestCase):
    def test_priority_from_other_positions_and_restricted_to_live_experts(self):
        sample=np.array([[[2,7,1,0,4,3,6,5]],[[3,2,5,0,31,1,7,8]]])
        counts=counts_from_routes(sample)
        self.assertEqual(counts[0,:8].tolist(),[0,0,2,1,0,0,0,1])
        active=np.array([[7,5,3,1,0,4,31,6]])
        self.assertEqual(refine(active,"dynamic",counts[0]).tolist(),[[7,5]])
        self.assertEqual(refine(active,"static",counts[0]).tolist(),[[3,7]])
        self.assertEqual(refine(active,"static",np.zeros(32,dtype=int)).tolist(),[[0,1]])
        with self.assertRaises(ValueError):refine(np.zeros((1,8),dtype=int),"dynamic",counts[0])

    def test_joint_depth_bill_and_wrong_expert_refused_even_at_equal_bytes(self):
        routes=np.array([[7,5,3,1,0,4,31,6]])
        selected=refine(routes,"dynamic",np.zeros(32,dtype=int))[0]
        rows=[[[e,4 if e in selected else 3,*budget(part,4 if e in selected else 3)]
                for e in sorted(routes[0])] for part in ("input","output")]
        self.assertEqual(tuple(v*24 for v in check_io(routes[0],selected,rows)),(273<<20,int(238.5*2**20)))
        rows[1][0],rows[1][1]=rows[1][1],rows[1][0]
        with self.assertRaises(ValueError):check_io(routes[0],selected,rows)

    def test_applied_masks_are_in_router_order_and_match_in_both_matrices(self):
        r=np.array([[[7,5,3,1,0,4,31,6]]])
        c=np.zeros((1,32),int);mask=np.full((2,1,1),3,dtype="u1")
        self.assertEqual(replay_choices(r,mask,"dynamic",c).tolist(),[[[7,5]]])
        for bad in (np.array([[[3]],[[5]]]),np.full((2,1,1),5)):
            with self.assertRaises(ValueError):replay_choices(r,bad,"dynamic",c)

    def test_timing_gate_ignores_prompt_cost_and_requires_both_requests(self):
        # Four periods, four repeats, two requests, seven synchronized single-ID steps.
        t=np.full((4,4,2,7),100.)
        t[[0,3],:,:,:4]=500.
        t[[0,3],:,0,4:]=75.;t[[0,3],:,1,4:]=95.
        cells,passed=clock_cells(t)
        self.assertEqual(cells[0]["dynamic"]["n"],24)
        self.assertEqual(cells[0]["dynamic"]["mean_ms"],75.)
        self.assertFalse(passed)
