import unittest

from harpq.protected_generation import greedy, compare


class ProtectedGenerationTest(unittest.TestCase):
    def test_prefill_predictions_do_not_leak_into_prompt_then_self_feed(self):
        seen = []
        def step(pos, token):
            seen.append(token)
            return [42, 13, 7, 4][pos]
        self.assertEqual(greedy((3,5),3,step), [13,7,4])
        self.assertEqual(seen,[3,5,13,7])

    def test_eos_during_prefill_is_not_end_but_generated_eos_is(self):
        seen = []
        def step(pos, token):
            seen.append(token)
            return (2,7,2)[pos]
        self.assertEqual(greedy((3,4),4,step),[7,2])
        self.assertEqual(seen,[3,4,7])
        for bad in (-1,True,32000):
            with self.assertRaises(ValueError):
                greedy((1,),2,lambda i,x:bad)

    def test_shared_wrong_trajectory_or_late_kv_mismatch_cannot_pass(self):
        def row(i,x,y):
            return dict(pos=i,input=x,top=y,context=i+1,logits="a"*64,kv="b"*64,
                        mask="c"*64,inputs="d"*64,products="e"*64)
        steps=[row(0,1,7),row(1,7,8)]
        compare(steps,list(steps),(1,),2)
        with self.assertRaises(ValueError):
            compare(steps,[steps[0],dict(steps[1],kv="f"*64)],(1,),2)
        wrong=[steps[0],dict(steps[1],input=8)]
        with self.assertRaises(ValueError):
            compare(wrong,wrong,(1,),2)
        with self.assertRaises(ValueError):
            compare(steps[:1],steps[:1],(1,),2)
