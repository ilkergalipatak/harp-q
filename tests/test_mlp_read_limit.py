import unittest
from types import SimpleNamespace

from harpq.mlp_read_limit import DownReadLimit, PREFIXES, SAVED, STAGE
from harpq.repaired_envelope import PACKAGE


class MlpReadTests(unittest.TestCase):
    def test_exact_w6_boundary_does_not_spend_savings_on_an_unadmitted_layer(self):
        costs=[STAGE*i for i in (1,2,3,4)];rows=4096;combined=[v+rows for v in costs]
        state=SimpleNamespace(prefix=2)
        for limit,want in ((combined[2]-1,2),(combined[2],None)):
            policy=DownReadLimit(limit,PACKAGE)
            quote,d,scope=policy._admit(costs,combined,state)
            self.assertEqual(d['prefix'],want)
            with scope:
                if want is None:
                    self.assertEqual(quote,costs[2]-SAVED)
                    self.assertEqual(len(state.matrix_prefixes),224)
                    for name,p in state.matrix_prefixes.items():
                        self.assertEqual(p,4 if name.endswith('.down_proj') else 2 if name.endswith('.gate_proj') else 3)
                else:self.assertEqual(quote,costs[1])
            self.assertFalse(hasattr(state,'matrix_prefixes'))

    def test_missing_fourth_stage_and_failure_leave_state_intact(self):
        costs=[STAGE*i for i in (1,2,3,4)]
        p=DownReadLimit(4*STAGE,PACKAGE);s=SimpleNamespace(prefix=3)
        self.assertEqual(p._admit(costs[:3],costs[:3],s)[1]['prefix'],3)
        with self.assertRaisesRegex(RuntimeError,'projection'):
            with p._admit(costs,costs,s)[2]:
                self.assertIs(s.matrix_prefixes,PREFIXES)
                raise RuntimeError('projection')
        self.assertFalse(hasattr(s,'matrix_prefixes'))
        with self.assertRaises(ValueError):p._admit([*costs[:3],costs[3]+4096],costs,s)
        with self.assertRaises(ValueError):DownReadLimit(4*STAGE,'other package')
