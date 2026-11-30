import unittest
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from harpq.granite_workload import choose,clock_panel,traffic_panel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_native_period import workload
from audit_granite_native_cache import check_guard


class WorkloadTests(unittest.TestCase):
    def test_tight_receipt_needs_both_probe_denials_and_exact_guard(self):
        def verify(cap,part,blocked,measured,denied=0):
            check_guard([[cap<<20,part<<20,blocked]],[[measured<<20,277<<20,300<<20,0,0,denied]],288)
        verify(288,180,2,288)
        for case in ((320,200,2,320),(288,180,1,288),(288,180,2,320),(288,180,2,288,1)):
            with self.assertRaises(ValueError):verify(*case)

    def test_frozen_strata_reject_duplicates_and_specials(self):
        stream=list(range(256));old=[stream[32:39],stream[100:112]]
        starts,rows=choose(stream,old,{0,31,120},16)
        self.assertEqual((starts,rows),choose(stream,old,{0,31,120},16))
        self.assertEqual(len(set(map(tuple,rows))),16)
        for j,(s,row) in enumerate(zip(starts,rows,strict=True)):
            self.assertLessEqual(j*16,s);self.assertLessEqual(s+4,(j+1)*16)
            self.assertEqual(row,stream[s:s+4]);self.assertFalse(set(row)&{0,31,120})
            self.assertFalse(any(row==r[i:i+4] for r in old for i in range(len(r)-3)))

    def test_no_silent_substitution_of_a_missing_stratum(self):
        with self.assertRaises(ValueError):choose([4]*128,[],set(),16)

    def test_worker_rejects_noncanonical_or_changed_id_stream(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"ids";rows=b"1 2 3 4 5 6 7\n"*2
            p.write_bytes(rows);seal=hashlib.sha256(rows).hexdigest()
            self.assertEqual(workload(p,seal,1),rows)
            with self.assertRaises(ValueError):workload(p,seal,5)
            for raw in (rows.replace(b"1 ",b"+1 "),rows.replace(b"7",b"49152"),rows.rstrip()):
                p.write_bytes(raw)
                for pin in (seal,hashlib.sha256(raw).hexdigest()):
                    with self.assertRaises(ValueError):workload(p,pin,1)

    def test_panel_gates_count_prompts_not_repeated_steps(self):
        ns=np.full((4,16,3),100_000_000,dtype=np.int64);ns[1:3]=75_000_000
        self.assertTrue(clock_panel(ns)["pass"])
        ns[1:3,:5]=101_000_000
        self.assertEqual(clock_panel(ns)["prompt_wins"],11)
        self.assertFalse(clock_panel(ns)["pass"])
        bills=np.full((3,16,2),100,dtype=np.int64);bills[1]=70
        self.assertTrue(traffic_panel(bills)["pass"])
        bills[1,:5,1]=100
        self.assertFalse(traffic_panel(bills)["pass"])
        with self.assertRaises(ValueError):clock_panel(ns[:,:8])
