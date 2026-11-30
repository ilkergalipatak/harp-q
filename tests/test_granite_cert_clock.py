import unittest
import importlib.util
from pathlib import Path
import sys,tempfile
from harpq.granite_cert_clock import panel_view,clock_jobs


class CertClockTests(unittest.TestCase):
    def test_cost_summary_counts_a_traversal_once_and_keeps_milestones_separate(self):
        from harpq.granite_cert_clock import deployment_costs
        workers={}
        for b,t,a,k,_ in clock_jobs(True):
            marks=dict(probe=500,first_position=800,first_prediction=1600)
            if a=='B':marks['table_ready']=200
            workers[f'{b}/{t}']=dict(decode_reads_file_h2d=[k+1,100,50],
                launch_to_ms=marks,supervisor_table_ms=0 if a=='A' else 20,gross_process_ms=9000,
                scored_prefill_mean_ms=700,engine_peak=200,host_peak=100)
        s=deployment_costs(workers)
        self.assertEqual(s['tight']['decode_reads_file_h2d_per_traversal'],[3,200,100])
        self.assertNotIn('launch_to_table_ready_ms',s['wide']['ordinary'])
        self.assertEqual(s['wide']['certified']['launch_to_table_ready_ms'],[200,200])
        workers['wide/p3-0']['decode_reads_file_h2d'][0]+=1
        with self.assertRaises(ValueError):deployment_costs(workers)

    def test_routed_ranges_use_previous_positions_only_and_reset_each_request(self):
        import numpy as np
        from harpq.granite_cert_clock import expected_reads
        from harpq.granite_extent import span
        ids=np.tile([6,2,1,0,3,4,5,7],(2,2,1,1))
        table=np.zeros((1,32),'u1');table[0,2]=1;table[0,5]=2
        rows,owned=expected_reads(ids,table)
        self.assertEqual(rows.shape,(2,2,1,2,8,8))
        self.assertEqual(rows[1,0,0,0,2].tolist(),[0,2,0,4,4,*span('input',0,4)[1:3],0])
        self.assertEqual(rows[0,1,0,1,5].tolist(),[0,5,1,3,3,*span('output',2,3)[1:3],2])
        size=sum(span(k,0,3)[2] for k in ('input','output'))
        self.assertTrue(np.all(owned==size))
        ids[0,0,0,0]=2
        with self.assertRaises(ValueError):expected_reads(ids,table)

    def test_startup_observer_copies_no_weights_and_preserves_child_log(self):
        spec=importlib.util.spec_from_file_location('gn_period',Path(__file__).resolve().parents[1]/'scripts/granite_native_period.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'out';data=b'GNCERT test\nGXPROBE test\nGNFEED 0 0 4 5\nGNFEED 0 15 6 7\n'
            with log.open('xb') as f:
                start,end,rc,marks=mod.observe_start([sys.executable,'-c','import sys;sys.stdout.buffer.write(sys.stdin.buffer.read())'],data,f,log)
            self.assertEqual((rc,log.read_bytes()),(0,data))
            self.assertTrue(start<=marks['table_ready']<=marks['probe']<=marks['first_position']<=marks['first_prediction']<=end)

    def test_order_reverses_requests_but_not_warmups_or_tokens(self):
        rows=[list(range(i,i+16)) for i in range(18)]
        p=dict(warmups=rows[:2],prompts=rows[2:])
        self.assertEqual(panel_view(p,1,1),rows[:2]+rows[10:][::-1])
        self.assertEqual(panel_view(p,0,0),rows[:10])
        for k,i in [(2,0),(1,4),(-1,1)]:
            with self.assertRaises(ValueError):panel_view(p,k,i)

    def test_all_qualifications_precede_abba_and_odd_waves_reverse(self):
        q=list(clock_jobs(False));clock=list(clock_jobs(True))
        self.assertEqual((len(q),len(clock)),(8,16))
        self.assertEqual(clock[:4],[('tight','p0-0','A',0,0),('tight','p0-1','A',1,0),
                                   ('tight','p1-1','B',1,1),('tight','p1-0','B',0,1)])
        self.assertEqual([a for b,t,a,k,i in clock if b=='wide' and k==0],list('ABBA'))
        self.assertEqual(len(set((b,t) for b,t,*_ in q+clock)),24)
