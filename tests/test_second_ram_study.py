import sys
import unittest
import os
import subprocess
import tempfile
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from second_ram_study import compare


class SecondRamStudyTests(unittest.TestCase):
    def test_token_clock_separates_first_and_last_from_inter_token_median(self):
        from second_ram_study import token_times
        self.assertEqual(token_times([10,12,17,21,22]),dict(first_ns=10,last_ns=21,gap_ns=4))
        for clock in ([10,12,17,21],[0,12,17,21,22],[10,12,11,21,22]):
            with self.assertRaises(ValueError):token_times(clock)

    def test_mps_quit_observes_exited_worker_even_after_failure(self):
        from second_ram_study import scoped_process
        lock='import fcntl,os; f=open(os.environ["CUDA_MPS_LOG_DIRECTORY"]+"/owner","a"); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);'
        control=[sys.executable,'-c','import sys;'+lock+
                 'open(f.name+".quit","x").close() if "-d" not in sys.argv and input()=="quit" else None']
        for status in (0,1):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                cmd=[sys.executable,'-c',lock+'f.write(str(os.getpid())); f.flush(); raise SystemExit('+str(status)+')']
                if status:
                    with self.assertRaises(subprocess.CalledProcessError):scoped_process(root,cmd,control=control)
                else:scoped_process(root,cmd,control=control)
                self.assertNotEqual(int((root/'logs/owner').read_text()),os.getpid())
                self.assertTrue((root/'logs/owner.quit').is_file())

    def test_residual_credit_cannot_change_h2d_precision_request_count_or_base_quote(self):
        a=dict(counts=dict(ssd_physical=4000000000,ram_hits=7168,requests=33792,weight_h2d=4706592768,
                           gpu_hits=4608),ledger=dict(quotes=[0,1800000000,3600000000,5400000000],
                           combined_charged=4200000000),elapsed_ns=10)
        b=dict(counts={**a['counts'],'ram_hits':8528,'ssd_physical':3654580224},elapsed_ns=9,
               ledger=dict(quotes=[0,1454580224,3254580224,5054580224],combined_charged=3854580224))
        self.assertEqual(compare(a,b,4,2)['saved'],345419776)
        for k in ('weight_h2d','requests','gpu_hits'):
            with self.assertRaises(ValueError):compare(a,{**b,'counts':{**b['counts'],k:1}},4,2)
        with self.assertRaises(ValueError):compare(a,b,2,2)
        with self.assertRaises(ValueError):compare(a,b,4,0)
        with self.assertRaises(ValueError):compare(a,{**b,'ledger':{**b['ledger'],'quotes':[0]*4}},4,1)
