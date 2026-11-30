import unittest
import sys
from pathlib import Path
import numpy as np

from harpq.anchor_wire import encode_request, score_events
from harpq.micro_wire import OwnStream


class MicroWireTests(unittest.TestCase):
    def test_wire_policy_checks_threads_and_band_width_independently(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        try:from audit_micro_wire import check_policy
        finally:sys.path.pop(0)
        r=dict(budget="small",placement="row",mode="scan",up_band_pages=8,threads=8)
        check_policy(r)
        for k,v in (("up_band_pages",1),("threads",1),("placement","full")):
            with self.assertRaises(ValueError):check_policy({**r,k:v})

    def test_page_set_difference_only_on_last_generated_position_is_not_missed(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        try:from audit_qcompact import compare_outputs
        finally:sys.path.pop(0)
        x=np.ones((19,4),dtype="f4");c=np.zeros((19,32,1),dtype="u2")
        other=c.copy();other[-1,7,0]=4
        proof=compare_outputs(x,c,(x,other))
        self.assertFalse(proof["passed"])
        self.assertEqual(proof["flips"],[[18,7,1]])

    def exercise(self, answers, horizon):
        events=[]
        req=encode_request(list(range(16)), horizon, "own")
        def emit(*fields):
            now=10+2*len(events)
            events.append((" ".join(map(str,(*fields,now))),now+1))
        wire=OwnStream(req,emit);wire.ready()
        consumed=[]
        for t,fed in enumerate(wire.inputs):
            consumed.append(fed)
            wire.accept(t,fed,123 if t<15 else answers[t-15])
        scores=score_events(0,events,req,"own")
        return consumed,scores

    def test_uses_own_previous_token_only_after_the_entire_prompt(self):
        fed,scores=self.exercise([31,21,19,17],4)
        self.assertEqual(fed,[*range(16),31,21,19])
        self.assertEqual(scores["tokens"],[31,21,19,17])
        self.assertEqual(scores["stop"],"horizon")

    def test_eos_during_generation_is_emitted_but_not_fed(self):
        fed,scores=self.exercise([31,2],4)
        self.assertEqual(fed,[*range(16),31])
        self.assertEqual(scores["stop"],"eos")

    def test_rejects_teacher_tail_wrong_order_or_wrong_input(self):
        req=encode_request(list(range(16)),4,"own")
        with self.assertRaises(ValueError):OwnStream(req+" 9",print)
        w=OwnStream(req,lambda *x:None)
        with self.assertRaises(ValueError):w.accept(0,0,10)
        w.ready()
        for args in ((1,1,8),(0,1,8),(0,0,32000)):
            with self.assertRaises(ValueError):w.accept(*args)
