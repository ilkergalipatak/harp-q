import unittest
from types import SimpleNamespace
from harpq.forward_read_limit import ForwardReadLimit


class FakeSession:
    quotes=(8192,16384,24576,32768)
    def aligned_read_quotes(self):return self.quotes
    def begin_read_limit(self,n):self.guard=n
    def end_read_limit(self):del self.guard;return self.charged


class ForwardReadLimitTests(unittest.TestCase):
    def test_rows_share_one_limit_before_either_source_reads(self):
        from contextlib import nullcontext
        class Ticket(nullcontext):
            quote=4096
            charged=4096
            returned=4000
        s=FakeSession();state=SimpleNamespace(prefix=4,counts={});row=Ticket()
        def forward():
            self.assertEqual(state.prefix,1)
            s.charged=s.guard;state.counts={'ssd_physical':s.guard}
        p=ForwardReadLimit(16384+4095,[1,2])
        p.run(s,state,'decode',(0,),1,forward,row_request=row)
        self.assertEqual(p.steps[0]['combined_quotes'],[12288,20480,28672,36864])
        self.assertEqual(p.steps[0]['combined_charged'],12288)
        self.assertEqual(p.steps[0]['row_io'],{'quoted':4096,'charged':4096,'returned':4000})
        self.assertFalse(p.stable_for_draft(s))
        with self.assertRaisesRegex(ValueError,'no eligible'):
            ForwardReadLimit(12287,[1,2]).run(s,state,'decode',(0,),1,lambda:self.fail(),row_request=row)
        self.assertFalse(hasattr(s,'guard'))
        row.charged=0
        with self.assertRaisesRegex(RuntimeError,'row'):
            p.run(s,state,'decode',(0,),1,forward,row_request=row)
    def test_highest_enabled_prefix_not_cheapest_or_silently_lowered(self):
        s=FakeSession();state=SimpleNamespace(prefix=4,counts={})
        p=ForwardReadLimit(16384,[1,3])
        def compute():
            self.assertEqual(state.prefix,1);self.assertEqual(s.guard,8192)
            s.charged=8192;state.counts={'ssd_physical':8192};return 17
        self.assertEqual(p.run(s,state,'decode',(0,),1,compute),17)
        self.assertEqual(state.prefix,4)
        self.assertEqual(p.steps[0]['charged'],8192)
        s.quotes=(0,8192,16384)
        def warm():
            self.assertEqual(state.prefix,3);s.charged=16384;state.counts={'ssd_physical':16384}
        p.run(s,state,'decode',(0,),1,warm)
        self.assertEqual([x['prefix'] for x in p.steps],[1,3])

    def test_rejects_before_forward_and_does_not_invent_an_unavailable_prefix(self):
        s=FakeSession();s.quotes=(4096,);state=SimpleNamespace(prefix=4)
        for limit,tiers in [(4095,[1]),(65536,[2])]:
            with self.assertRaisesRegex(ValueError,'no eligible'):
                ForwardReadLimit(limit,tiers).run(s,state,'prompt',(0,),4,lambda:self.fail())
            self.assertFalse(hasattr(s,'guard'))

    def test_fallback_reports_only_completed_bytes_and_error_releases_guard(self):
        s=FakeSession();state=SimpleNamespace(prefix=4,counts={'ssd_physical':4096,'fallback_projections':1})
        p=ForwardReadLimit(8192,[1]);s.charged=8192
        p.run(s,state,'decode',(0,),1,lambda:None)
        self.assertEqual(p.steps[0]['completed'],4096)
        state.counts={'ssd_physical':4096}
        with self.assertRaisesRegex(RuntimeError,'ledger'):p.run(s,state,'decode',(0,),1,lambda:None)
        def bad():raise LookupError
        with self.assertRaises(LookupError):p.run(s,state,'decode',(0,),1,bad)
        self.assertFalse(hasattr(s,'guard'));self.assertEqual(state.prefix,4)

    def test_only_explicit_nonempty_whitelist_and_uint64_bytes(self):
        for n,tiers in [(True,[1]),(-1,[1]),(1<<64,[1]),(0,[]),(10,[1,1]),(10,[True]),(10,[5])]:
            with self.assertRaises(ValueError):ForwardReadLimit(n,tiers)
