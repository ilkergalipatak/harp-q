import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from freeze_mlp_holdout import fresh_panel, confirmation
from score_mlp_holdout import shared_prefix


class MlpConfirmationTests(unittest.TestCase):
    def test_unchanged_prefix_checks_argmax_even_for_close_scores(self):
        x=np.zeros((2,12,4),dtype='f4');y=x.copy();y[:,8:,0]=5
        self.assertEqual(shared_prefix(x,y),0)
        y[:,7,1]=.0001
        with self.assertRaises(ValueError):shared_prefix(x,y)
        with self.assertRaises(ValueError):shared_prefix(x[:,:7],x[:,:7])

    def test_prior_and_between_window_guards_and_duplicate_filter(self):
        t=np.arange(2048);train=t[470:580];valid=t[1500:1600]
        rows=fresh_panel(t,train,valid,[(460,540)],strata=2)
        self.assertEqual(len(rows),2)
        self.assertTrue(all(s+65+64<=460 or s>=604 for s in rows))
        self.assertGreaterEqual(rows[1]-rows[0],129)
        self.assertFalse(any(1500<=s and s+65<=1600 for s in rows))
        with self.assertRaises(ValueError):fresh_panel(t,train,valid,[(0,len(t))],strata=2)

    def test_native_gate_requires_loss_improvement_and_tail_guard_together(self):
        good=np.full(64,-.02)
        self.assertTrue(confirmation(good,(20,10),(19,10))['pass'])
        self.assertFalse(confirmation(good,(20,10),(19,11))['pass'])
        self.assertFalse(confirmation(good,(20,10),(20,9))['pass'])
        self.assertFalse(confirmation(good*.25,(20,10),(18,9))['pass'])
        noisy=good.copy();noisy[-8:]=.20;noisy[:56]=-.045
        self.assertFalse(confirmation(noisy,(20,10),(19,10))['pass'])
