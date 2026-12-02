import unittest
from harpq.static_lane_twin import static_twin, fixed_groups


class StaticLaneTwinTest(unittest.TestCase):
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
