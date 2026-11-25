import unittest
import numpy as np
from harpq.mistral_interactions import windows, arms, select, gate


class InteractionTests(unittest.TestCase):
    def test_different_parts_of_same_corpus_never_overlap_old_or_other_arm(self):
        ids=np.arange(32000); old=[1000]
        a,x=windows(ids,'search',old); b,y=windows(ids,'gate',old+a)
        self.assertEqual((x.shape,y.shape),((8,129),(16,129)))
        self.assertEqual(a[0],436); self.assertEqual(b[0],1436)
        with self.assertRaises(ValueError): windows(ids,'search',[a[0]+128])
        with self.assertRaises(ValueError): windows(ids,'test',[])

    def test_all_pairs_cost_eight_blocks_not_two_independent_best_groups(self):
        modes=arms()
        self.assertEqual(len(modes),37)
        self.assertEqual(modes['p26'],[8,9,10,11,24,25,26,27])
        scores={k:np.full((8,128),5.) for k in modes}
        scores['g0'][:]=3; scores['g1'][:]=4; scores['p26'][:]=1.25
        s=select(scores)
        self.assertEqual((s['joint'],s['additive']),('p26','p01'))
        self.assertEqual(s['interactions']['p26'],-3.75)
        scores['p26'][0,1]=np.nan
        with self.assertRaises(ValueError): select(scores)

    def test_gate_requires_both_controls_and_consistency_across_windows(self):
        base=np.full((16,128),3.); candidate=base.copy()
        candidate[:9]-=.4
        self.assertFalse(gate(candidate,base,base,base)['passed'])
        candidate[9:11]-=.4
        self.assertTrue(gate(candidate,base,base,base)['passed'])
        self.assertFalse(gate(candidate,candidate,base,base)['passed'])
        self.assertFalse(gate(candidate,base,base,candidate)['passed'])
        with self.assertRaises(ValueError): gate(candidate[:8],base,base,base)

    def test_native_probe_uses_only_the_frozen_and_confirmed_winner(self):
        from harpq.mistral_interactions import native_blocks
        blocks=arms()['p26']; g={'gate':{'passed':True},'rows':{'joint':{'blocks':blocks}}}
        self.assertEqual(native_blocks('p26',g,g),blocks)
        with self.assertRaises(ValueError): native_blocks('p02',g,g)
        for bad in ({**g,'gate':{'passed':False}},{**g,'gate':{'passed':1}}):
            with self.assertRaises(ValueError): native_blocks('p26',bad,g)
            with self.assertRaises(ValueError): native_blocks('p26',g,bad)

    def test_factorial_decomposes_actual_failed_profile_and_never_changes_it(self):
        from harpq.mistral_interactions import old_profile_ablation, decompose
        frozen=[0,1,26,27,28,29,30,31]
        self.assertEqual(old_profile_ablation(frozen),
                         dict(w4=[],head=[0,1],tail=list(range(26,32)),both=frozen))
        with self.assertRaises(ValueError): old_profile_ablation(list(range(8)))
        loss={k:np.full((8,128),v) for k,v in dict(w4=4,head=7,tail=3,both=5).items()}
        result=decompose(loss)
        self.assertEqual(result['head_on_w4'],3);self.assertEqual(result['tail_on_w4'],-1)
        self.assertEqual(result['interaction'],-1);self.assertEqual(result['total'],1)

    def test_failed_calibration_blocks_access_to_confirmation_even_if_claim_is_truthy(self):
        from harpq.mistral_interactions import require_calibration_pass
        for value,link in ((False,'bound'),(1,'bound'),('yes','bound'),(True,'stale')):
            with self.assertRaisesRegex(ValueError,'confirmation withheld'):
                require_calibration_pass({'gate':{'passed':value},'search_sha256':link},'bound')
        require_calibration_pass({'gate':{'passed':True},'search_sha256':'bound'},'bound')
