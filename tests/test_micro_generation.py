import unittest
import numpy as np
from harpq.micro_generation import aligned, prompt128, verify_rolling


class GenerationTests(unittest.TestCase):
    def test_registered_systems_pair_fails_on_pure_page_reordering(self):
        from harpq.micro_generation import trajectory_pass
        match=dict(equal=True,same_stop=True)
        proof=dict(passed=True,rank_differences=1)
        self.assertTrue(trajectory_pass(match,proof,ordered=False))
        self.assertFalse(trajectory_pass(match,proof,ordered=True))
        proof['rank_differences']=0
        self.assertTrue(trajectory_pass(match,proof,ordered=True))
        for changed in (dict(equal=False,same_stop=True),dict(equal=True,same_stop=False)):
            self.assertFalse(trajectory_pass(changed,proof,ordered=True))
        self.assertFalse(trajectory_pass(match,{**proof,'passed':False},ordered=True))

    @staticmethod
    def scores(tokens):
        z=np.zeros((15+len(tokens),8),np.float32)
        for t,k in enumerate(tokens,15):z[t,k]=1
        return z

    def test_first_different_emission_is_scored_but_not_fed_to_comparison(self):
        d=[1,3,2];p=[1,4,5,2]
        r=aligned(d,p,self.scores(d),self.scores(p))
        self.assertEqual((r['common_emissions'],r['compared_positions'],r['equal']),(1,17,False))
        self.assertEqual(r['first_difference'],dict(emission_index=1,position=16,dense=3,physical=4,dense_margin=1.0))

    def test_identical_eos_and_late_divergent_eos(self):
        for d,p,n,equal in [([2],[2],16,True),([2],[1,2],16,False),([1]*16,[1]*15+[2],31,False)]:
            r=aligned(d,p,self.scores(d),self.scores(p))
            self.assertEqual((r['compared_positions'],r['equal']),(n,equal))

    def test_four_token_protocol_does_not_accept_early_non_eos_or_overrun(self):
        t=[1,3,4,5]
        self.assertEqual(aligned(t,t,self.scores(t),self.scores(t),horizon=4)['compared_positions'],19)
        for bad in (t[:3],t+[3]):
            with self.assertRaises(ValueError):
                aligned(bad,bad,self.scores(bad),self.scores(bad),horizon=4)

    def test_short_and_inconsistent_streams_are_not_equivalence(self):
        for d,p in [([1],[2]),([2,3,2],[2]),([1]*17,[2])]:
            with self.assertRaises(ValueError):aligned(d,p,self.scores(d),self.scores(p))
        with self.assertRaises(ValueError):aligned([2],[2],self.scores([1]),self.scores([2]))

    def test_only_registered_prompt_reaches_wire(self):
        ids=np.zeros((512,65),np.int64);ids[128]=np.arange(65)+20
        self.assertEqual(prompt128(ids),list(range(20,36)))
        with self.assertRaises(ValueError):prompt128(ids[:1])

    def test_replication_uses_only_the_old_first_stratum_prompt_not_the_continuation(self):
        from harpq.micro_generation import systems_pair
        a=np.zeros((512,65),np.int64);b=a.copy()
        a[1]=np.arange(65)+40;b[2]=np.arange(65)+140
        a[128]=np.arange(65)+240;b[128]=np.arange(65)+340
        expected={"wiki":list(range(40,56)),"play":list(range(140,156))}
        self.assertEqual(systems_pair(a,b),expected)
        a[1,16:]=13;b[2,16:]=17
        self.assertEqual(systems_pair(a,b),expected)
        b[128,:16]=a[1,:16]
        with self.assertRaises(ValueError):systems_pair(a,b)

    def test_rolling_requires_one_new_position_and_a_full_weight_read_per_emission(self):
        self.assertEqual(verify_rolling([[16,16,100]],1,100),100)
        self.assertEqual(verify_rolling([[16,16,100],[1,17,100]],2,100),200)
        for calls in ([[16,16,100]], [[16,16,100],[17,17,100]],
                      [[16,16,100],[1,1,100]], [[16,16,100],[1,17,0]]):
            with self.assertRaises(ValueError):verify_rolling(calls,2,100)
