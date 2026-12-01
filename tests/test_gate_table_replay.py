import unittest
import numpy as np
from harpq.gate_table_dev import compare
from harpq.mistral_gate_scale import decision
from scripts.replay_gate_table_dev import replay


class WindowReplay(unittest.TestCase):
    def test_paired_window_replay_rejects_mean_preserving_reassignment(self):
        rng=np.random.default_rng(47)
        c=rng.uniform(1,3,(64,64))
        x=dict(original=c+.01,anchor=c+.02,table=c,q4=c+.03)
        q=decision(c,x['q4'])
        report=dict(primary=compare(c,x['original'],x['anchor']),vs_q4=q,windows={
            arm:{'prefill':loss[:,:16].mean(1).tolist(),'suffix':loss[:,16:].mean(1).tolist()}
            for arm,loss in x.items()})
        self.assertTrue(replay(report)['advance'])
        report['windows']['table']['suffix'].reverse()
        with self.assertRaises(ValueError): replay(report)
