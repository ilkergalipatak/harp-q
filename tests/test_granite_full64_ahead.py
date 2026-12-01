import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_native_period import workload
from harpq.granite_full64_ahead import cohort,clock_metrics


class LongAheadTest(unittest.TestCase):
    def test_position_thirds_do_not_hide_a_late_reversal_or_swap_arms(self):
        from harpq.granite_full64_ahead import thirds
        s=np.full((8,48),100000000,dtype="i8")
        a=s.copy();a[:,:32]//=2;a[:,32:]*=2
        for cap,cells in (("tight",[s,a,a,s]),("wide",[a,s,s,a])):
            out=thirds(cells,cap)
            self.assertEqual([w["mean_ratio"] for w in out["bins"]],[.5,.5,2.])
            self.assertEqual([w["prompt_wins"] for w in out["bins"]],[8,8,0])
            self.assertFalse(out["consistent"]);self.assertEqual(out["n_per_arm_per_bin"],256)
        self.assertTrue(thirds([s,s//2,s//2,s],"tight")["consistent"])
        with self.assertRaises(ValueError):thirds([s[:,:32]]*4,"tight")
    def test_negative_qualification_is_publishable_but_never_opens_a_clock(self):
        from audit_granite_full64_ahead import numerical_gate
        good=dict(exact_scores=640,ordered_layer_routes=15360,exact_consumed_ids=640,exact_argmax=640)
        bad=dict(good,exact_scores=631)
        self.assertFalse(numerical_gate([good,good,bad,good],False))
        with self.assertRaises(ValueError):numerical_gate([good,good,bad,good],True)
        with self.assertRaises(ValueError):numerical_gate([good]*3,False)
        self.assertTrue(numerical_gate([good]*4,True))
    def test_panel_is_disjoint_from_old_pilot_and_keeps_original_prefix_witness_indices(self):
        rows=[[i]*16 for i in range(18)]
        panel=dict(warmups=rows[:2],prompts=rows[2:])
        ids,items=cohort(panel,True)
        self.assertEqual(ids,[0,1,*range(4,12)])
        self.assertEqual(items,[rows[i] for i in ids])
        self.assertEqual(cohort(panel,False),([2,3],rows[2:4]))
        panel["prompts"][3]=rows[2]
        with self.assertRaises(ValueError):cohort(panel,True)

    def test_long_panel_explicitly_allows_only_ten_short_prompts(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"ids"
            for n,correct in ((2,False),(10,True)):
                data=b"1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\n"*n;p.write_bytes(data)
                args=p,hashlib.sha256(data).hexdigest(),n//2
                if correct:self.assertEqual(workload(*args,positions=64,prompt_only=True,long_panel=True),data)
                else:
                    with self.assertRaises(ValueError):workload(*args,positions=64,prompt_only=True,long_panel=True)

    def test_confirmation_roster_only_reuses_four_full_length_controls(self):
        rows=[[i]*16 for i in range(18)]
        panel=dict(warmups=rows[:2],prompts=rows[2:])
        indices,items=cohort(panel,"confirmation")
        self.assertEqual(indices,[0,1,2,3,12,13,14,15,16,17])
        self.assertEqual(items,[rows[i] for i in indices])
        with self.assertRaises(ValueError):cohort(panel,"typo")

    def test_confirmation_rejects_even_one_changed_control_witness(self):
        from audit_granite_full64 import confirm_controls
        new=list(range(10))
        confirm_controls(new,[0,1,100,101,102,103,104,105,106,107],[2,3])
        for j in range(4):
            with self.subTest(j=j), self.assertRaises(ValueError):
                confirm_controls([99 if i==j else i for i in new],
                                 [0,1,100,101,102,103,104,105,106,107],[2,3])

    def test_repaired_clock_requires_two_exact_different_rosters_and_same_binaries(self):
        from admit_granite_gate8_clock import admit
        orig=dict(exact=True,common="a");confirm=dict(exact=True,roster="four-controls-six-new",common="b")
        def seals(x,y):return {b+"/build/native/cuda/harpq_granite_full":z for b,z in (("tight",x),("wide",y))}
        p=seals("1"*64,"2"*64);spec=admit(orig,confirm,p,p)
        self.assertEqual(spec["executables"],{"tight":"1"*64,"wide":"2"*64})
        for a,b,q in ((dict(orig,exact=False),confirm,p),(orig,dict(confirm,exact=False),p),
                      (orig,orig,p),(confirm,orig,p),(orig,dict(confirm,common="a"),p),
                      (orig,confirm,seals("1"*64,"3"*64))):
            with self.subTest(a=a,b=b,q=q),self.assertRaises(ValueError):admit(a,b,p,q)

    def test_gate_uses_all_eight_prompts_and_both_adjacent_pairs(self):
        a=np.ones((8,48))*100
        r=clock_metrics([a,.8*a,.8*a,a],"tight")
        self.assertTrue(r["passes"]);self.assertAlmostEqual(r["cluster_upper95"],.8)
        self.assertFalse(clock_metrics([a,.5*a,1.1*a,a],"tight")["passes"])
        self.assertTrue(clock_metrics([.8*a,a,a,.8*a],"wide")["passes"])
        with self.assertRaises(ValueError):clock_metrics([a[:,:16]]*4,"tight")
