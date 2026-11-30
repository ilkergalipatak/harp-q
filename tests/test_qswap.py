import unittest
import numpy as np
from harpq.qswap import choose_layers,bill,decision,capacity


class SwapTest(unittest.TestCase):
    def test_train_only_extension_buys_eight_down_at_equal_bytes(self):
        base=np.zeros(32);delta=np.tile(np.arange(32)[::-1,None],(1,32))
        self.assertEqual(choose_layers(base,delta,count=8),list(range(24,32)))
        self.assertEqual(bill(20,8),bill(472,4))
        with self.assertRaises(ValueError):choose_layers(base,delta,count=0)

    def test_training_screen_rejects_ties_and_outlier_only_mean_improvement(self):
        from harpq.qswap import screen20_decision
        w={k:np.full(32,3.) for k in ("original","few4","few8","fixed8")}
        self.assertFalse(screen20_decision(w)["advance"])
        w["few8"][0]=1
        self.assertFalse(screen20_decision(w)["advance"])
        w["few8"][:17]=2
        self.assertTrue(screen20_decision(w)["advance"])
        w["fixed8"][:]=1
        self.assertFalse(screen20_decision(w)["advance"])

    def test_remaining_capacity_obeys_guards_on_both_sides_of_blocked_span(self):
        self.assertEqual(capacity(60,[(20,25)],width=5,guard=5),5)
        self.assertEqual(capacity(19,[(5,12)],width=5,guard=5),0)
        self.assertEqual(capacity(25,[],width=5,guard=5),3)
        self.assertEqual(capacity(4,[],width=5,guard=5),0)

    def test_all_four_controls_charge_the_same_framed_increment(self):
        self.assertEqual(bill(924,0),121110528)
        self.assertEqual(bill(472,4),bill(924,0))
        with self.assertRaises(ValueError):bill(472,-1)

    def test_layer_choice_uses_only_paired_training_effect_with_low_id_ties(self):
        base=np.arange(32,dtype="f8")
        probes=np.tile(base,(32,1));probes[[5,2,20]]-=.1;probes[27]-=.2
        self.assertEqual(choose_layers(base,probes),[2,5,20,27])
        self.assertEqual(choose_layers(base,np.tile(base,(32,1))),[0,1,2,3])
        with self.assertRaises(ValueError):choose_layers(base,probes[:4])

    def test_paired_policy_gate_requires_both_equal_byte_controls_and_external(self):
        v=np.linspace(2,4,64)
        arms=dict(swap=v,static_swap=v+.03,old=v+.02,old_static=v+.03,external=v)
        self.assertTrue(decision(arms)["passed"])
        arms["old_static"]=v-.001
        self.assertFalse(decision(arms)["passed"])
        arms["old_static"]=v+.03;arms["external"]=v-.015
        self.assertFalse(decision(arms)["passed"])
