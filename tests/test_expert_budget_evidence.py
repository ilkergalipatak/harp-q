import itertools
import unittest

from harpq.expert_read_budget import plan_experts
from harpq.expert_budget_evidence import exhaustive, stage_slots, check_projection
from harpq.chunk_codec import plan_chunks


class ExpertBudgetEvidenceTests(unittest.TestCase):
    def test_budget_is_known_before_router_runs(self):
        self.assertEqual([stage_slots(n,p) for n in (3,1) for p in ('tight','roomy')],[7,12,3,4])
        for n in (0,9,True):
            with self.assertRaises(ValueError):stage_slots(n,'roomy')

    def test_oracle_matches_independent_allocation_including_exact_ties(self):
        for probs,capacity,lane in itertools.product(([[.5,.5],[.5,.5]],[[.75,.25],[.25,.75]]),
                                                    range(3,14),('gate','round-robin')):
            ids=[[7,1],[1,5]]
            self.assertEqual(exhaustive(ids,probs,capacity,lane),plan_experts(ids,probs,4096,capacity*4096,lane))

    def test_bytes_from_geometry_reject_an_uncharged_residual_and_activation_copy(self):
        layout=plan_chunks((256,512));chunks=list(layout.chunks())
        ph=sum(c.physical_bytes for c in chunks);lo=sum(c.logical_bytes for c in chunks)
        c=dict(name='w3',rows=2,effective=2,stop=0,discarded=0,chunks=len(chunks)*2,requests=2,
               gpu_hits=0,ram_hits=0,ssd_physical=ph*2,ssd_logical=lo*2,weight_h2d=lo*2,activation_h2d=0,activation_d2h=0)
        self.assertEqual(check_projection(c,'w3',2,2,layout),ph*2)
        for key in ('activation_d2h','ssd_physical','effective','chunks','rows','ram_hits','weight_h2d'):
            with self.assertRaises(ValueError):check_projection(dict(c,**{key:c[key]+1}),'w3',2,2,layout)
