import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_budget_history_cli import observed


class JointHistoryTests(unittest.TestCase):
    def test_only_ordered_observed_events_count_as_output(self):
        events=[dict(event='token',request=0,position=i,id=t) for i,t in enumerate([12,34],1)]
        final=dict(event='done',request=0,result=dict(token_ids=[12,34]))
        self.assertEqual(observed([*events,final],2)['token_ids'],[12,34])
        for bad in ([*events[::-1],final], [events[0],final], [*events,dict(final,request=1)],
                    [events[0],dict(events[1],id=35),final]):
            with self.assertRaises(ValueError):observed(bad,2)
