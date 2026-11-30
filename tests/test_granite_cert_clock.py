import unittest
import importlib.util
from pathlib import Path
import sys,tempfile
from harpq.granite_cert_clock import panel_view,clock_jobs


class CertClockTests(unittest.TestCase):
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
