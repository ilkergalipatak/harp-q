import unittest
from harpq.marian_encoder_host import screen, HostRecords, visit_pattern, host_schedule, ttft_pass


class EncoderHost(unittest.TestCase):
    def test_clock_has_warm_host_tags_and_counterbalanced_roles(self):
        arms=[host_schedule(i,4) for i in range(6)]
        self.assertEqual([a for a,_ in arms],['zero','lru','bypass','bypass','lru','zero'])
        self.assertEqual(arms[-1][1],[0,1,3,2,1,0])
        self.assertEqual(arms[2][1],[0,1,0,1,2,3])
        good=dict(round_ratios=[.89,.88],ratio_ci95=[.86,.94],candidate={'p95_ms':45},control={'p95_ms':50})
        self.assertTrue(ttft_pass([good,good]))
        for change in [dict(round_ratios=[.91,.87]),dict(ratio_ci95=[.7,1]),dict(candidate={'p95_ms':51})]:
            self.assertFalse(ttft_pass([good,{**good,**change}]))
    def test_reads_selected_slots_on_demand_and_authenticates_hits(self):
        for policy in ('zero','lru','bypass'):
            slots=[bytearray(1) for _ in range(0 if policy=='zero' else 3)]
            tier=HostRecords(policy,slots);scratch=bytearray(1);events=[];checks=[];reads=[]
            def fetch(i,dst):reads.append(i);dst[0]=i;return 1
            def verify(i,dst):checks.append(i);self.assertEqual(dst[0],i)
            for j in range(2):
                for i in range(6):
                    data,n,slot=tier.acquire(i,scratch,fetch,verify);events.append([i,n,slot])
                    self.assertEqual(data[0],i)
                self.assertEqual(events[-6:],visit_pattern(policy,j,1))
            self.assertEqual(len(checks),12)
            self.assertEqual(len(reads),9 if policy=='bypass' else 12)

    def test_corrupt_hit_is_never_served_again_without_reloading(self):
        slots=[bytearray(1) for _ in range(3)];t=HostRecords('bypass',slots);scratch=bytearray(1)
        def fill(i,dst):dst[0]=23;return 1
        def check(i,dst):
            if dst[0]!=23:raise ValueError('wrong retained record')
        t.acquire(2,scratch,fill,check);slots[0][0]=24
        with self.assertRaises(ValueError):t.acquire(2,scratch,fill,check)
        self.assertEqual(t.acquire(2,scratch,fill,check)[1],1)
    def test_three_slots_need_bypass_on_a_six_block_scan(self):
        trace=[[[i,4096,4000] for i in range(6)] for _ in range(4)]
        x=screen(trace,4096,4000)
        self.assertEqual([x[k]['reads'] for k in ('zero','lru','bypass')],[24,24,15])
        self.assertEqual(x['lower_bound'],15)
        self.assertEqual(x['bypass']['host_bytes'],3*4096)
        self.assertEqual(x['bypass']['h2d'],24*4000)

    def test_rejects_repeated_missing_and_fabricated_block_visits(self):
        row=[[i,4096,4000] for i in range(6)]
        for bad in [row[:-1],list(reversed(row)),row[:-1]+row[:1],row[:-1]+[[5,4096,1024]]]:
            with self.assertRaises(ValueError):screen([row,bad],4096,4000)
