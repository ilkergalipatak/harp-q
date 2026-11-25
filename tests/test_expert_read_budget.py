import itertools
import unittest

from harpq.expert_read_budget import expert_stage_bytes, plan_experts


class ExpertBudgetTests(unittest.TestCase):
    def test_charge_includes_all_three_projections_and_physical_padding(self):
        self.assertEqual(expert_stage_bytes(4096,14336),47_841_280)
        self.assertGreater(expert_stage_bytes(256,512),3*256*512//4)

    def test_reserve_bases_first_and_never_select_an_idle_expert(self):
        args=([[7,0]],[[.80,.20]],4096)
        self.assertEqual(plan_experts(*args,3*4096+4095,'gate'),{0:1,7:2})
        self.assertEqual(plan_experts(*args,3*4096+4095,'round-robin'),{0:2,7:1})
        self.assertEqual(plan_experts(*args,2*4096,'gate'),{0:1,7:1})
        self.assertEqual(plan_experts(*args,99*4096,'gate'),{0:4,7:4})
        with self.assertRaises(ValueError):plan_experts(*args,8191,'gate')

    def test_repeated_routes_charge_shared_stage_once_and_match_exhaustive_optimum(self):
        routes=[[6,1],[6,2],[6,1]]
        probs=[[.75,.25],[.5,.5],[.75,.25]]
        # Common denominator 16: sum of squared weights by expert, not biggest single row.
        mass=[2,4,22]
        for slots in range(3,13):
            options=[p for p in itertools.product(range(1,5),repeat=3) if sum(p)==slots]
            best=max(options,key=lambda p:(sum(m*(0,4,6,7)[n-1] for m,n in zip(mass,p)),p))
            plan=plan_experts(routes,probs,8192,slots*8192,'gate')
            self.assertEqual([plan[e] for e in (1,2,6)],list(best))
            self.assertEqual(plan,plan_experts(routes[::-1],probs[::-1],8192,slots*8192,'gate'))
            self.assertEqual(sum(plan_experts(routes,probs,8192,slots*8192,'round-robin').values()),slots)

    def test_malformed_or_unbounded_dispatch_fails_before_admission(self):
        for routes,weights in [([],[]),([[0,0]],[[.5,.5]]),([[0,1]],[[float('nan'),.5]]),
                               ([[0,1]],[[.6,.6]]),([[0,1]],[]),([[0,1]]*9,[[.5,.5]]*9)]:
            with self.assertRaises(ValueError):plan_experts(routes,weights,4096,10*4096,'gate')
