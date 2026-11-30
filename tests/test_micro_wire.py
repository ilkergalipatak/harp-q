import unittest

from harpq.anchor_wire import encode_request, score_events
from harpq.micro_wire import OwnStream


class MicroWireTests(unittest.TestCase):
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
