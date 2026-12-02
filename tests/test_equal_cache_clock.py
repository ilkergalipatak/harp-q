from copy import deepcopy
import unittest

from harpq.equal_cache_clock import assess, split_extent
from harpq.protected_lanes import lane_ranks
import numpy as np


class EqualCacheClockTest(unittest.TestCase):
    def test_rank_table_round_trips_sparse_and_complement_planes(self):
        # The kernel uses a single signed lookup per input channel.
        pairs = np.array([[1, 30], [0, 9]], dtype="u1")
        rank = lane_ranks(pairs, 64)
        protected = [1, 30, 32, 41]
        remaining = sorted(set(range(64))-set(protected))
        np.testing.assert_array_equal(rank[protected], np.arange(4))
        np.testing.assert_array_equal(rank[remaining], -1-np.arange(60))
        self.assertEqual(rank.dtype, np.int16)
        with self.assertRaises(ValueError):
            lane_ranks(pairs, 96)

    def test_only_crossing_extent_splits_and_cache_is_fully_funded(self):
        cap = 210 << 20
        for size, count in ((458752, 3584), (589824, 3585)):
            lengths = [s for i in range(3584) for s in split_extent(i*size, size, cap)]
            self.assertEqual(len(lengths), count)
            self.assertEqual(sum(lengths), size*3584)
            prefix = 0
            for length in lengths:
                prefix += length
                if prefix >= cap:
                    break
            self.assertEqual(prefix, cap)
        self.assertEqual(split_extent(0, 32, 0), (32,))

    @staticmethod
    def scopes():
        result = []
        for block, arms in enumerate((("resident","three","four"),("four","three","resident"))):
            for arm in arms:
                mb, calls, fill, coldcalls = {"three":(1358,388,210,60),"four":(1806,402,210,47),
                                             "resident":(1596,896,1008,672)}[arm]
                ns = 5_000_000 if arm == "resident" else 10_000_000
                rows = [dict(row=r,cold=r==4,first=ns+20 if r==4 else None,
                             steps=[[j,ns,mb<<20,mb<<20,calls,262144*(16+j),0.,0.] for j in range(9)])
                        for r in (4,2*block,2*block+1)]
                result.append(dict(arm=arm,block=block,scope=f"run-{block}{arm}.scope",fill_ns=10,
                                   cold=[fill<<20,coldcalls,210<<20],common=13934542848,
                                   host=4<<30,device=15<<30,events="oom 0\noom_kill 0",rows=rows))
        return result

    def test_reports_control_specific_wins_and_rejects_false_parity(self):
        rows = self.scopes()
        result = assess(rows)
        self.assertTrue(all(x["pass"] for x in result["comparisons"].values()))
        self.assertEqual(result["methods"]["resident"]["decode_ms"], 5.)
        for edit in (lambda r:r.reverse(), lambda r:r[0].update(scope=r[1]["scope"]),
                     lambda r:r[0]["cold"].__setitem__(2,0),
                     lambda r:r[4]["rows"][1]["steps"][1].__setitem__(3,0),
                     lambda r:r[0]["rows"][0]["steps"][3].__setitem__(6,float("nan"))):
            broken = deepcopy(rows)
            edit(broken)
            with self.assertRaises(ValueError):
                assess(broken)

    def test_median_win_alone_is_not_a_pass(self):
        # A better median cannot hide a bad tail, or a worse ready TTFT.
        for which in ("decode_tail", "ttft"):
            rows = self.scopes()
            for rec in rows:
                if rec["arm"] != "resident":
                    continue
                for req in rec["rows"][1:]:
                    req["steps"][8 if which == "decode_tail" else 0][1] = 20_000_000
            ans = assess(rows)["comparisons"]["four"]
            self.assertEqual(ans["prompt_wins"], 4)
            self.assertEqual(ans["delta_pct"], -50.)
            self.assertFalse(ans["pass"])
