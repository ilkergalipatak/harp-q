import unittest
import numpy as np

from harpq.checkpoint_block import ATTN, expert_names
from harpq.mixtral_vo import panel, stage, packet_plan, CLOCK_ORDER


class MixedVOTests(unittest.TestCase):
    def test_pilot_gate_is_paired_and_one_slow_round_vetoes_the_candidate(self):
        from harpq.mixtral_vo import decision
        base=np.zeros(48,dtype=bool);base[:10]=True
        other=base.copy();other[:5]=False;other[-1]=True
        d=decision(base,other,100,115,[100]*3,[115,112,110])
        self.assertEqual((d['rescued'],d['broken'],d['pass']), (5,1,True))
        self.assertFalse(decision(base,other,100,115,[100]*3,[116,112,110])['pass'])
        self.assertFalse(decision(base,other,100,116,[100]*3,[100]*3)['pass'])
        with self.assertRaises(ValueError):
            decision(base[:-1],other,100,115,[100]*3,[110]*3)

    def test_disjoint_measured_slices_and_separate_warmup(self):
        prompts = np.arange(96, dtype=np.int64).reshape(6,16)
        old = np.arange(1000,1064).reshape(16,4)
        ids = panel(prompts,old)
        np.testing.assert_array_equal(ids[0], [12,13,14,15])
        np.testing.assert_array_equal(ids[1:], [row[s:s+4] for row in prompts for s in (0,8)])
        old[5] = ids[3]
        with self.assertRaises(ValueError): panel(prompts,old)

    def test_only_vo_gets_residuals_and_each_arm_occupies_each_clock_slot(self):
        for p in (2,3,4):
            self.assertEqual([stage(n,p) for n in (*ATTN,*expert_names(7))],[2,2,p,p,2,2,2])
        for slots in (*CLOCK_ORDER,*zip(*CLOCK_ORDER)):
            self.assertEqual(set(slots),{2,3,4})
        with self.assertRaises(ValueError): stage(ATTN[3],1)
        with self.assertRaises(ValueError): stage('other',3)

    def test_trace_rejects_equal_length_residual_for_wrong_projection(self):
        from types import SimpleNamespace
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from audit_mixtral_traffic import verify_trace
        names = [*ATTN,*(n for e in range(8) for n in expert_names(e))]
        layouts = {n:SimpleNamespace(chunk_count=1) for n in names}
        packets = {(n,s,0):('harpq_extent',1,i,s*4096,4096)
                   for i,n in enumerate(names) for s in range(4)}
        args = (3,0,[[1,5]]*4,layouts,packets)
        expected = list(packet_plan(*args))
        bad = expected.copy()
        bad[bad.index(packets[ATTN[2],2,0])] = packets[ATTN[0],2,0]
        with self.assertRaises(ValueError):
            verify_trace([' '.join(map(str,row)) for row in bad],packet_plan(*args))
