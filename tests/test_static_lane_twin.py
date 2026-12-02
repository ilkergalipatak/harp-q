import unittest
from harpq.static_lane_twin import static_twin, fixed_groups


class StaticLaneTwinTest(unittest.TestCase):
    def test_transient_high_reads_once_after_verified_parent_and_middle(self):
        from harpq.first_use_groups import TransientTerminal
        class Reader:
            tail = None
            def read(self,stage,row):
                if stage==1 and self.base!=row:raise ValueError("unverified parent")
                self.base=row if stage==0 else None
                return stage
            def fetch_terminal(self,row):return row
        class Bank(TransientTerminal,Reader):pass
        b=Bank(); b.base=None
        with self.assertRaises(ValueError):b.take_terminal(0)
        b.read(0,0)
        with self.assertRaises(ValueError):b.take_terminal(0)
        b.read(1,0)
        self.assertEqual(b.take_terminal(0),0)
        with self.assertRaises(ValueError):b.take_terminal(0)
        b.read(0,0);b.read(1,0);b.read(0,8)
        with self.assertRaises(ValueError):b.take_terminal(0)
        with self.assertRaises(ValueError):b.read(1,16)
        with self.assertRaises(ValueError):b.take_terminal(16)
        b.tail=object();b.read(0,0);b.read(1,0)
        with self.assertRaises(ValueError):b.take_terminal(0)

    def test_hold_and_precision_are_independent_accounting_dimensions(self):
        from harpq.static_lane_twin import ephemeral_bill
        for arm,calls in (("paired",5376),("twin",3882)):
            seq=[ephemeral_bill(arm,j) for j in range(9)]
            self.assertEqual(sum(x[2] for x in seq),15624<<20)
            self.assertEqual(sum(x[3] for x in seq),calls)
            self.assertEqual([x[4]>>20 for x in seq],[0,0,0,210,210,210,210,0,0])

    def test_zero_retention_must_still_reproduce_constant_high_scores_and_kv(self):
        from copy import deepcopy
        from harpq.static_lane_twin import constant_equivalence
        r={"arm":"paired","block":0,"rows":[dict(row=i,warm=(i==4),
                steps=[[j]+[None]*10+["1"*64,"2"*64] for j in range(9)]) for i in (4,0,1)]}
        c=deepcopy(r)
        self.assertEqual(constant_equivalence(r,c),27)
        c["rows"][1]["steps"][8][12]="3"*64
        with self.assertRaises(ValueError):constant_equivalence(r,c)

    def test_language_screen_scores_the_same_nine_predictions_per_real_history(self):
        import numpy as np
        from harpq.lane_residency import classify_live_trace, trace_targets
        lz=np.zeros((64,64))
        known=np.zeros((64,63))
        known[:,15:24]=-1
        scores=trace_targets(lz,known)
        self.assertEqual(scores.shape,(64,9))
        self.assertTrue(np.all(scores==1))
        control={k:scores.copy() for k in ("mixed","q4","static","high","middle")}
        control["static"]+=.1
        self.assertTrue(classify_live_trace(control)["passed"])
        control["mixed"][32:]+=.03
        self.assertFalse(classify_live_trace(control)["passed"])
        with self.assertRaises(ValueError):
            classify_live_trace(dict(control,high=scores.T))
        with self.assertRaises(ValueError):
            trace_targets(lz.T[:63],known)

    def test_terminal_is_not_admitted_until_matching_middle_and_terminal_verify(self):
        from harpq.first_use_groups import PairedAdmission
        class Reader:
            def read(self,stage,row):
                if stage == 1 and row != self.parent:
                    raise ValueError("no verified parent")
                self.parent = row if stage==0 else None
                return (stage,row)
        class Bank(PairedAdmission, Reader):
            tail, parent, valid = object(), None, False
            def store_terminal(self,row):
                if not self.valid:
                    raise ValueError("corrupt terminal")
        bank = Bank()
        bank.ready = set()
        with self.assertRaises(ValueError):
            bank.read(1,0)
        bank.read(0,0)
        with self.assertRaises(ValueError):
            bank.read(1,0)
        self.assertFalse(bank.ready)
        bank.valid = True
        for row in (112,0):
            bank.read(0,row)
            self.assertEqual(bank.read(1,row),(1,row))
        self.assertEqual(bank.ready,{0})
        bank.valid = False
        bank.read(0,0)
        bank.read(1,0)  # the verified terminal survives, not the ancestors

    def test_fixed_twin_does_not_read_an_uninitialized_or_failed_slot(self):
        from harpq.first_use_groups import TwinAdmission
        class Bank(TwinAdmission):
            offset=[(0,1,0),(1,1,None)]
            cache,ready=None,set()
            reads=0
            def fetch(self,k):
                self.reads+=1
                if self.reads==2:
                    raise ValueError("bad stripe")
                return bytes([10+k])
            def write_slot(self,c,n,value):
                self.cache[c:c+n]=value
        bank=Bank()
        self.assertEqual(bank.get(0),b"\x0a")
        bank.cache=bytearray(1)
        with self.assertRaises(ValueError):bank.get(0)
        self.assertFalse(bank.ready)
        self.assertEqual(bank.get(0),b"\x0a")
        self.assertEqual(bank.get(0),b"\x0a")
        self.assertEqual(bank.get(1),b"\x0b")
        self.assertEqual(bank.reads,4)

    def test_first_use_bills_the_whole_first_touch_without_rebuying_ancestors(self):
        from harpq.static_lane_twin import first_use_bill
        for arm, first_calls, total, calls in (("paired",672,14574,4256), ("twin",448,15624,3882)):
            steps = [first_use_bill(arm,j) for j in range(9)]
            self.assertEqual(steps[3], (0,0,1806<<20,first_calls,210<<20))
            self.assertEqual(sum(s[2] for s in steps), total<<20)
            self.assertEqual(sum(s[3] for s in steps), calls)
            self.assertEqual([j for j,s in enumerate(steps) if s[-1]], [3,4,5,6])
            high = [first_use_bill(arm,j,constant_high=True) for j in range(9)]
            self.assertEqual(high[0],steps[3])
            self.assertTrue(all(s==steps[4] for s in high[1:]))
        with self.assertRaises(ValueError):
            first_use_bill("twin",-1)

    def test_live_audit_detects_invisible_kv_drift_and_uncharged_transitions(self):
        from copy import deepcopy
        from harpq.static_lane_twin import live_bill, assess_live, TWIN_ORDERS
        records = []
        for b,arms in enumerate(TWIN_ORDERS):
            for arm in arms:
                rows = []
                for row in (4,2*b,2*b+1):
                    steps, old = [],0
                    for j in range(9):
                        buy,n,p,c,held = live_bill(arm,j)
                        kv = 262144*(16+j)
                        steps.append([j,100,1,buy,n,p,c,buy+p,old,held,kv,"a"*64,"b"*64,15<<30,16<<30])
                        old = held
                    rows.append(dict(row=row,warm=row==4,steps=steps))
                records.append(dict(arm=arm,block=b,scope=f"{b}{arm}",cold=0,initial=[0,0],host=1<<30,
                                    device=16<<30,common=13934542848,events="oom 0\noom_kill 0",rows=rows))
        self.assertEqual(assess_live(records)["matches"], 54)
        for panel in ("repeat","fresh","constant"):
            from harpq.static_lane_twin import first_use_bill
            changed = deepcopy(records)
            for rec in changed:
                rec["panel"]=panel
                for row in rec["rows"]:
                    row["row"]+=16 if panel=="fresh" else 0
                    old=0
                    for j,s in enumerate(row["steps"]):
                        x,n,p,c,held=first_use_bill(rec["arm"],j,constant_high=panel=="constant")
                        s[3:10]=[x,n,p,c,p,old,held]
                        old=held
            self.assertEqual(assess_live(changed,panel=panel)["matches"],54)
            changed[1]["rows"][1]["steps"][0 if panel=="constant" else 3][7]-=1
            with self.assertRaises(ValueError):
                assess_live(changed,panel=panel)
        for k,val in ((3,0),(7,0),(8,0),(12,"f"*64)):
            broken = deepcopy(records)
            broken[3]["rows"][2]["steps"][7 if k==8 else 3][k] = val
            with self.assertRaises(ValueError):
                assess_live(broken)

    def test_short_live_trace_pays_for_both_endpoints_and_the_cache_transition(self):
        from harpq.static_lane_twin import live_bill
        for a, expected, calls in (("paired",15372,4704), ("twin",15624,3882)):
            steps = [live_bill(a,j) for j in range(9)]
            self.assertEqual(sum(v[0]+v[2] for v in steps), expected<<20)
            self.assertEqual(sum(v[1]+v[3] for v in steps), calls)
            self.assertEqual([j for j,v in enumerate(steps) if v[0]], [3])
            self.assertEqual([j for j,v in enumerate(steps) if v[4]], [3,4,5,6])
            self.assertEqual(steps[7][4], 0)
        with self.assertRaises(ValueError):
            live_bill("paired", 9)

    def test_matched_audit_rejects_unequal_scores_or_reused_representation(self):
        from copy import deepcopy
        import test_equal_cache_clock as fixtures
        from harpq.static_lane_twin import assess_twin
        rr = []
        old = fixtures.EqualCacheClockTest.scopes()
        for b, arms in enumerate((("paired","twin"),("twin","paired"))):
            for a in arms:
                v = deepcopy(next(r for r in old if r["block"] == b and r["arm"] == "resident"))
                v.update(arm=a, scope=f"{a}{b}", opened=["common.pack", "coupled.pack" if a=="paired" else "twin.pack"])
                if a == "twin":
                    v["cold"] = [210<<20,50,210<<20]
                for row in v["rows"]:
                    row["seals"] = ["c"*64]*9
                    for s in row["steps"]:
                        s[4] = 448 if a=="paired" else 398
                rr.append(v)
        self.assertFalse(assess_twin(rr)["comparisons"]["twin"]["pass"])
        for key in ("open", "score", "call"):
            broken = deepcopy(rr)
            if key == "open":
                broken[1]["opened"].append("four.pack")
            elif key == "score":
                broken[1]["rows"][1]["seals"][0] = "f"*64
            else:
                broken[1]["rows"][2]["steps"][5][4] = 448
            with self.assertRaises(ValueError):
                assess_twin(broken)

    def test_compacted_origin_and_cache_addresses_are_independent(self):
        from harpq.static_lane_twin import directory
        d = directory()
        self.assertEqual(len(d), 448)
        self.assertEqual(d[14], (14*4718592, 3735552, 14*4718592))
        self.assertIsNone(d[2*14+6+28][2])  # 35th even group
        self.assertIsNone(d[3*14+2][2])     # 17th odd group
        self.assertEqual(d[-1][0]+d[-1][1], 1806<<20)
        cached = sorted((c,n) for o,n,c in d if c is not None)
        self.assertEqual(cached[-1][0]+cached[-1][1], 210<<20)
        self.assertTrue(all(left+n == right for (left,n),(right,_) in zip(cached,cached[1:])))

    def test_role_hashes_are_selected_without_requantization(self):
        native = [[f"{2*i+r:064x}" for r in range(2)] for i in range(32)]
        mid = [[f"{64+2*i+r:064x}" for r in range(2)] for i in range(32)]
        claimed = [native[i] if not i%2 else mid[i] for i in range(32)]
        self.assertEqual(static_twin(native, mid, claimed), 64)
        claimed[13] = native[13]
        with self.assertRaises(ValueError):
            static_twin(native, mid, claimed)

    def test_static_cache_charges_only_whole_groups_at_same_budget(self):
        groups = list(fixed_groups())
        self.assertEqual(len(groups), 448)
        self.assertEqual(sum(n for _,_,n,_ in groups), 1806<<20)
        self.assertEqual(sum(n for _,_,n,hit in groups if hit), 210<<20)
        self.assertEqual(sum(n for _,_,n,hit in groups if not hit), 1596<<20)
        self.assertEqual(sum(not hit for _,_,_,hit in groups), 398)
