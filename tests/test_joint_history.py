import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_budget_history_cli import observed


class JointHistoryTests(unittest.TestCase):
    def test_dense_natural_replay_right_pads_only_after_last_consumed_id(self):
        from joint_history_dense import causal_batch
        batch,slices=causal_batch([([1,10,11],[12,13,14]),([1,20],[21,2])])
        self.assertEqual(batch,[[1,10,11,12,13],[1,20,21,2,2]])
        self.assertEqual(slices,[(2,5),(1,3)])
        with self.assertRaises(ValueError):causal_batch([([1],[])])

    def test_natural_series_uses_fixed_rows_not_their_continuations(self):
        import numpy as np
        from joint_history_inputs import selection
        data=np.arange(64*65).reshape(64,65)
        expected=selection(data)
        self.assertEqual(expected,{'w15':list(range(15*65,15*65+16)),'w47':list(range(47*65,47*65+16))})
        data[:,16:]=0
        self.assertEqual(selection(data),expected)
        with self.assertRaises(ValueError):selection(data[:63])

    def test_dense_replay_requires_the_same_deterministic_workspace_before_cuda(self):
        import os
        from unittest.mock import patch
        from joint_history_dense import deterministic_workspace
        for val in ('',':16:8'):
            with patch.dict(os.environ,CUBLAS_WORKSPACE_CONFIG=val),self.assertRaisesRegex(ValueError,'CUBLAS'):
                deterministic_workspace()
        with patch.dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'):
            deterministic_workspace()

    def test_groups_use_only_history_and_include_rejected_trial_rows(self):
        from audit_joint_history import inputs_for
        prompt=[10,11,12,13,10,11];tokens=[12,777,88,99]
        groups,stats=inputs_for(prompt,tokens,4,True,start_stable=True)
        self.assertEqual(groups,[[12,13],[777],[88]])
        self.assertEqual(stats,dict(decode_passes=3,proposed=1,accepted=0))
        groups,stats=inputs_for(prompt,tokens,4,True,start_stable=False)
        self.assertEqual(groups,[[12],[777],[88]])
        self.assertEqual(stats['proposed'],0)
        groups,stats=inputs_for(prompt,[12,13,2],4,True,start_stable=True)
        self.assertEqual(groups,[[12,13]])
        self.assertEqual(stats,dict(decode_passes=1,proposed=1,accepted=1))

    def test_only_ordered_observed_events_count_as_output(self):
        events=[dict(event='token',request=0,position=i,id=t) for i,t in enumerate([12,34],1)]
        final=dict(event='done',request=0,result=dict(token_ids=[12,34]))
        self.assertEqual(observed([*events,final],2)['token_ids'],[12,34])
        for bad in ([*events[::-1],final], [events[0],final], [*events,dict(final,request=1)],
                    [events[0],dict(events[1],id=35),final]):
            with self.assertRaises(ValueError):observed(bad,2)
