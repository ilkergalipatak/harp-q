import unittest
from harpq.two_ready import decode_pair,encode_pair,Lanes,schedule,event_clock,require_qualification


class TwoReady(unittest.TestCase):
    @staticmethod
    def systems_history():
        rows={}
        for k in ('wiki','play'):
            common=dict(tokens=[7]*16,positions=31,stop='horizon')
            rows['g4-oracle-'+k]=common.copy()
            for cap in (2,4):
                rows[f'g{cap}-physical-{k}']=dict(**common,full_pass=True,
                    strict_common=dict(passed=True,rank_differences=0))
        return dict(passed=True,systems_replication={'wiki':1,'play':2},
                    physical_exact={'wiki':True,'play':True},periods=rows)

    def test_two_ready_admission_rejects_wrong_pair_early_stop_and_rank_change(self):
        from harpq.two_ready import require_systems_history
        require_systems_history(self.systems_history())
        at_limit=self.systems_history()
        for tag,row in at_limit['periods'].items():
            if tag.endswith('wiki'):
                row['tokens']=[7]*15+[2];row['stop']='eos'
        require_systems_history(at_limit)
        for path,value in [(('systems_replication','play'),128),(('physical_exact','wiki'),False),
                           (('periods','g4-oracle-play','stop'),'eos'),
                           (('periods','g2-physical-play','strict_common','rank_differences'),1),
                           (('periods','g4-physical-play','tokens'),[8]*16)]:
            r=self.systems_history();v=r
            for key in path[:-1]:v=v[key]
            v[path[-1]]=value
            with self.assertRaises(ValueError):require_systems_history(r)
        q=dict(passed=True,clock=False,prior='older',periods={
            f'g{g}-p{j}-{p}':dict(tokens=32,exact=[True,True]) for j,(g,p,_) in enumerate(schedule(False))})
        require_qualification(q,prior='older')
        with self.assertRaises(ValueError):require_qualification(q,prior='newer')

    def test_future_tokens_and_duplicate_prompts_rejected(self):
        a,b=list(range(16)),list(range(20,36))
        self.assertEqual(decode_pair(encode_pair([a,b])),[a,b])
        for x in ([a,a],[a,b+[5]],[a,b[:-1]],[[32000]*16,b]):
            with self.assertRaises(ValueError):encode_pair(x)

    def test_eos_does_not_feed_or_block_other_lane(self):
        a,b=list(range(16)),list(range(20,36))
        m=Lanes([a,b]);self.assertEqual(m.next('paired'),[(0,a),(1,b)])
        m.accept(0,2);m.accept(1,9)
        self.assertEqual(m.next('paired'),[(1,[9])])
        for _ in range(15):m.accept(1,9)
        self.assertEqual(m.next('paired'),[])
        with self.assertRaises(ValueError):m.accept(0,3)
        s=Lanes([a,b]);self.assertEqual(s.next('serial'),[(0,a)])
        s.accept(0,2);self.assertEqual(s.next('serial'),[(1,b)])

    def test_clock_repeats_both_lane_orders(self):
        self.assertEqual(len(schedule(False)),4)
        for g in (2,4):
            rows=[(a,rev) for cap,a,rev in schedule(True) if cap==g]
            self.assertEqual(len(set(rows)),4)
            self.assertEqual(rows[0][0],rows[-1][0]);self.assertEqual(rows[1][0],rows[2][0])
        with self.assertRaises(ValueError):require_qualification({'passed':True,'periods':{}})

    def test_receipts_include_queue_wait_and_reject_lane_relabel(self):
        req=encode_pair([list(range(16)),list(range(20,36))])
        frames=[['READY 100',103],['TOKEN 0 0 2 111',113],['TOKEN 1 0 9 123',126],['TOKEN 1 1 2 130',135]]
        r=event_clock(req,frames,'paired',90)
        self.assertEqual(r['ttft_ns'],[10,23]);self.assertEqual(r['completion_ns'],[10,32])
        self.assertEqual(r['makespan_ns'],32);self.assertEqual(r['itl_ns'],[[],[9]])
        with self.assertRaises(ValueError):event_clock(req,[frames[0],frames[2],frames[1],frames[3]],'paired',90)

    def test_second_request_never_pays_another_cold_gpu_load(self):
        from harpq.two_ready import mandatory_tables
        cold=[['b',2,22,10],['a',3,25,10],['c',4,21,10]]
        warm,sources=mandatory_tables(cold,10,10)
        self.assertEqual(warm,[['b',2,0,10],['a',3,0,0],['c',4,21,10]])
        self.assertEqual(sources,['ram','gpu','disk'])

    def test_reductions_preserve_original_batch_one_geometry(self):
        import numpy as np
        from harpq.two_ready import per_lane
        a=np.arange(16).reshape(2,1,8)
        def original(x):
            self.assertEqual(x.shape,(1,1,8));return x.sum(-1,keepdims=True)
        z=per_lane(a,original,np.concatenate)
        np.testing.assert_array_equal(z,a.sum(-1,keepdims=True))

    def test_clock_uses_queue_wait_and_total_tokens_over_total_time(self):
        from harpq.two_ready_stats import compare_clock
        cells={}
        for j,(g,p,rev) in enumerate(schedule(True)):
            span=60 if p=='serial' else (36 if rev else 24)
            cells[f'g{g}-p{j}-{p}']=dict(tokens=32,order=['b','a'] if rev else ['a','b'],
                file_h2d=[100,120] if p=='serial' else [60,65],timing=dict(makespan_ns=span,
                ttft_ns=[2,32] if p=='serial' else [4,4],completion_ns=[30,60] if p=='serial' else [span,span],
                itl_ns=[[1]*15,[2]*15]))
        v=compare_clock(cells)['2']
        self.assertEqual(v['throughput_ratio'],2)
        for got,want in zip(v['order_ratios'],[2.5,60/36],strict=True):self.assertAlmostEqual(got,want)
        self.assertEqual(v['arms']['serial']['mean_ttft_s'],17/1e9)
        self.assertEqual(v['arms']['serial']['by_service_position']['ttft_s'],[2/1e9,32/1e9])
