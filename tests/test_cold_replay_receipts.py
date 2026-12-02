import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_cold_replay import check_role


class ColdReplayReceipt(unittest.TestCase):
    def setUp(self):
        self.gate = np.ones((112, 128), 'f4')
        self.gate[12:28] = 0
        ids = list(range(12)) + list(range(28, 112))
        reads = [[0, 12, 12*151552], [28, 84, 84*151552]]
        self.row = dict(i=1, skip=16, kept=ids, paid=ids[:20],
                        reads=reads, guest=96*151552, h2d=96*147456,
                        optional_guest=20*143360, optional_h2d=20*139264)

    def test_require_exact_ranges_and_observed_bytes(self):
        check_role(self.row, self.gate, 2)
        for change in [dict(guest=0), dict(reads=[[0, 96, 96*151552]]),
                       dict(paid=list(range(20))), dict(optional_guest=1),
                       dict(h2d=(112*147456)), dict(optional_h2d=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_role({**self.row, **change}, self.gate, 2)

    def test_warm_ram_does_not_issue_parent_reads(self):
        for gib, layer in [(4, 1), (2, 0)]:
            row = {**self.row, 'i': layer, 'guest': 0, 'reads': []}
            check_role(row, self.gate, gib)
            with self.assertRaises(ValueError):
                check_role({**row, 'reads': self.row['reads']}, self.gate, gib)
