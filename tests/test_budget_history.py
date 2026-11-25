import unittest
from types import SimpleNamespace

from harpq.demand_cli import verify_history_profile
from harpq.forward_read_limit import ForwardReadLimit
from harpq.repaired_envelope import DEMAND_TABLE


class BudgetHistoryTests(unittest.TestCase):
    def test_keeps_fixed_w4_and_accepts_only_the_two_evaluated_adaptive_profiles(self):
        cfg=dict(model='mistral-repaired',prefix=2,cohort=False,limit=4<<30,eligible=[2,3],
                 caches=(256<<20,256<<20),compact=True,extent=True,pin=DEMAND_TABLE)
        verify_history_profile(**cfg)
        verify_history_profile(**dict(cfg,caches=(256<<20,1280<<20),eligible=[3,2]))
        verify_history_profile(**dict(cfg,limit=None,eligible=None,caches=(0,0),compact=False,extent=False,pin=None))
        for bad in (dict(cohort=True),dict(model='tiny'),dict(prefix=3),dict(limit=(4<<30)-1),
                    dict(eligible=[3]),dict(eligible=[2,2,3]),dict(caches=(0,0)),dict(compact=False),
                    dict(extent=False),dict(pin='0'*64)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):verify_history_profile(**dict(cfg,**bad))

    def test_waits_for_stable_admission_across_the_cold_w4_to_warm_w6_transition(self):
        class Session:
            quotes=(40,80,120,160)
            def aligned_read_quotes(self):return self.quotes
            def begin_read_limit(self,n):self.quote=n
            def end_read_limit(self):return self.quote
        s=Session();p=ForwardReadLimit(100,[2,3]);st=SimpleNamespace(prefix=2,counts={})
        def do(fallback=0):
            st.counts=dict(ssd_physical=s.quote,fallback_projections=fallback)
            s.quotes=(20,40,90,130)
            return st.prefix
        self.assertFalse(p.stable_for_draft(s))
        self.assertEqual(p.run(s,st,'prompt',(0,),8,do),2)
        self.assertFalse(p.stable_for_draft(s))
        self.assertEqual(p.run(s,st,'decode',(0,),1,do),3)
        self.assertTrue(p.stable_for_draft(s))
        p.run(s,st,'decode',(0,),2,lambda:do(1))
        self.assertFalse(p.stable_for_draft(s))

    def test_live_cli_tokens_cannot_disagree_with_final_request_summary(self):
        from scripts.check_budget_history_cli import observed
        events=[dict(event='token',request=0,position=1,id=2),
                dict(event='done',request=0,result=dict(token_ids=[2]))]
        self.assertEqual(observed(events)['token_ids'],[2])
        for bad in (events[::-1],events[:-1],events+[events[0]],
                    [dict(events[0],position=2),events[1]],
                    [dict(events[0],id=4),events[1]]):
            with self.assertRaises(ValueError):observed(bad)
