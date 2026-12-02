from copy import deepcopy
import unittest

from test_paired_decode_clock import fixture
from harpq.lane_decode_clock import assess


def runs():
    data = fixture()
    warm = [dict(deepcopy(data[i]), warm=True, row=4) for i in (1, 0)]
    for j, r in enumerate(warm + data):
        r["ordinal"] = j
        static = r["arm"] == "static"
        r["policy"] = "SQ3A0001" if static else "HQLAN001"
        for s in r["steps"]:
            s["streams"] = [448, 0, 0] if static else [0, 448, 448]
    return warm + data


class LaneClockTest(unittest.TestCase):
    def test_correct_slower_result_is_not_a_speed_win(self):
        result = assess(runs())
        self.assertEqual(result["prompt_wins"], 0)
        self.assertFalse(result["latency_pass"])
        self.assertEqual(result["timings"]["harp_relative_pct"]["decode_median_ms"], 100)

    def test_reject_relabelled_old_codec_or_wrong_reads_even_on_warmup(self):
        for edit in (lambda a: a[0].update(policy="HARP1904"),
                     lambda a: a[0].update(arm="unknown"),
                     lambda a: a[4]["steps"][2].update(streams=[448, 0, 0]),
                     lambda a: a[1]["steps"][5].update(streams=[0, 448, 448]),
                     lambda a: a[0].update(ordinal=1),
                     lambda a: a[0]["steps"][0].update(lz_err=float("nan"))):
            rows = runs()
            edit(rows)
            with self.assertRaises(ValueError):
                assess(rows)
