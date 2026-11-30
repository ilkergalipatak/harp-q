import unittest
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from harpq.granite_workload import choose,clock_panel,traffic_panel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_native_period import workload
from audit_granite_native_cache import check_guard,reference
from harpq.granite_native_cache import slot_map
from harpq.granite_full import verify_greedy


class WorkloadTests(unittest.TestCase):
    def test_free_history_verifies_first_and_last_generated_id_not_teacher_predictions(self):
        z=np.eye(5,dtype="<f4")[[4,2,1,0,3,4]];prompt=[1,1,1];ids=[1,1,1,1,0,3]
        verify_greedy(z,ids,prompt)
        for bad in ([1,1,1,2,0,3],[1,1,1,1,0,4],[1,4,1,1,0,3],ids[:-1]):
            with self.assertRaises(ValueError):verify_greedy(z,bad,prompt)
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

    def test_long_spans_exclude_interior_fourgrams_and_cross_prompt_repeats(self):
        ids=list(range(900));blocked=[ids[115:129],ids[630:647]]
        ids[58:101]=ids[370:413]
        args=dict(count=16,width=16,seed=620421)
        starts,rows=choose(ids,blocked,{14,180},**args)
        self.assertEqual((starts,rows),choose(ids,blocked,{14,180},**args))
        seen={tuple(r[i:i+4]) for r in blocked for i in range(len(r)-3)}
        for j,(s,row) in enumerate(zip(starts,rows,strict=True)):
            self.assertTrue(900*j//16<=s<=900*(j+1)//16-16)
            grams={tuple(row[i:i+4]) for i in range(13)}
            self.assertFalse(grams & seen);seen.update(grams)
            self.assertEqual(row,ids[s:s+16]);self.assertFalse(set(row)&{14,180})
        with self.assertRaises(ValueError):choose(list(range(12))*4,[],set(),count=2,width=16,seed=1)
        with self.assertRaises(ValueError):choose(ids,[],set(),width=3)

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

    def test_long_clock_accepts_only_the_registered_continuation_denominator(self):
        x=np.full((4,16,16),100_000_000,dtype="i8");x[1:3]=88_000_000
        r=clock_panel(x,decode_steps=16)
        self.assertTrue(r["pass"]);self.assertEqual(r["intervals_per_arm"],512)
        self.assertEqual(r["prompt_wins"],16)
        for steps in (3,15,17,32):
            with self.assertRaises(ValueError):clock_panel(x,decode_steps=steps)
        with self.assertRaises(ValueError):clock_panel(x)

    def test_context32_never_implicitly_extends_a_legacy_stream(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"ids";raw=(" ".join(["49151"]*32)+"\n").encode()*10
            p.write_bytes(raw);pin=hashlib.sha256(raw).hexdigest()
            self.assertEqual(workload(p,pin,5,positions=32),raw)
            for size in (7,8,31,33):
                with self.assertRaises(ValueError):workload(p,pin,5,positions=size)
            p.write_bytes(raw[:-6]);pin=hashlib.sha256(p.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):workload(p,pin,5,positions=32)

    def test_cache_oracle_counts_first_touches_after_seven_positions(self):
        ranks=np.tile(np.arange(32),(24,1));tiers=np.frombuffer(slot_map(ranks,True,width=1),"u1").reshape(24,32)
        routes=np.tile(np.arange(6,14),(32,24,1));routes[30:,:,0]=0
        tr,per,size=reference(dict(ordered=routes),ranks,tiers,True,width=1,archived=False)
        self.assertEqual(tr.shape,(32,24,2,8,8))
        self.assertEqual(tr[30,0,0,0,7],0);self.assertEqual(tr[31,0,0,0,7],1)
        self.assertEqual(size[29].sum(),0);self.assertGreater(size[30,0],0)
        np.testing.assert_array_equal(per,tr[:,:,:,:,[5,6]].sum((1,2,3)))
