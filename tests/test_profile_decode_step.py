import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
from contextlib import ExitStack

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from profile_decode_step import Ledger, bind_fetch


class DecodeProfileTest(unittest.TestCase):
    def test_counts_index_and_prebound_payload_callback_exactly_once_and_restores(self):
        monitor=SimpleNamespace(fetch=lambda x:2*x)
        monitor.reader=SimpleNamespace(fetch=monitor.fetch)
        t=Ledger(iter(range(4)).__next__)
        original=monitor.fetch
        with ExitStack() as stack:
            bind_fetch(stack,monitor,t)
            self.assertEqual((monitor.fetch(2),monitor.reader.fetch(3)),(4,6))
        self.assertIs(monitor.reader.fetch,original)
        self.assertIs(monitor.fetch,original)
        self.assertEqual(t.count,{"gate file read and copy":2})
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
