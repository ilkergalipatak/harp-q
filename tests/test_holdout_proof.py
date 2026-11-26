import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_mlp_holdout import decision


class HoldoutProofTests(unittest.TestCase):
    def test_fewer_total_failures_do_not_hide_more_non_marker_failures(self):
        old=np.ones(64);new=old-.025
        good=decision(old,new,(12,5),(9,5))
        self.assertTrue(good['pass']);np.testing.assert_allclose(good['interval'],[-.025,-.025])
        fail=decision(old,new,(12,5),(9,6))
        self.assertFalse(fail['pass']);self.assertFalse(fail['checks']['other_errors'])
        with self.assertRaises(ValueError):decision(old,new[:32],(12,5),(9,5))
