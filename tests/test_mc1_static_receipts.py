import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class MatchedRuns(unittest.TestCase):
    def test_equal_page_count_alone_does_not_reproduce_an_arm(self):
        from audit_mc1_static_external import identical
        record = dict(scope="run-a.scope", batches=[{"order": [8, 9], "pages": 16}],
                      windows={"micro": [2., 3.]}, down_depths={"micro": [2, 3]})
        repeat = copy.deepcopy(record)
        repeat["scope"] = "run-b.scope"
        identical(record, repeat)
        for key, value in [("batches", [{"order": [9, 8], "pages": 16}]),
                           ("windows", {"micro": [3., 2.]}),
                           ("down_depths", {"micro": [3, 2]}), ("scope", "run-a.scope")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                identical(record, {**repeat, key: value})
