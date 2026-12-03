import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from profile_decode_step import Ledger


class DecodeProfileTest(unittest.TestCase):
    def test_disjoint_scope_includes_unwrapped_work_and_repeated_labels(self):
        times=iter([0,2,4,6,9,12])
        t=Ledger(lambda:next(times))
        def outer():
            self.assertEqual(t.call("CPU",lambda:7),7)
            t.call("CPU",lambda:None)
        t.call("other",outer)
        self.assertEqual(t.exclusive,{"CPU":5,"other":7})
        self.assertEqual(t.count,{"CPU":2,"other":1})
    def test_exception_unwinds_without_counting_it_as_parent_work(self):
        times=iter([0,3,7,9])
        t=Ledger(lambda:next(times))
        with self.assertRaises(ZeroDivisionError):
            t.call("root",lambda:t.call("child",lambda:1/0))
        self.assertEqual(t.exclusive,{"child":4,"root":5})
        self.assertFalse(t.children)
