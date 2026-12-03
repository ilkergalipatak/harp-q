from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from harpq.group_lookahead import PairPipeline


class PipelineTest(unittest.TestCase):
    def test_overlaps_only_one_future_and_never_overwrites_the_current_slot(self):
        for ahead in (False,True):
            next_started=Event();release=Event();calls=[]
            slots=[bytearray(1),bytearray(1)]
            def fetch(row,slot):
                calls.append(row)
                if row==8 and ahead:
                    next_started.set()
                    if not release.wait(2):raise RuntimeError("not released")
                slots[slot][0]=row
                return 1
            with ThreadPoolExecutor(1) as worker:
                pipe=PairPipeline(worker.submit,fetch,1,groups=3,layers=2,ahead=ahead)
                slot=pipe.take(0)
                try:
                    if ahead:self.assertTrue(next_started.wait(2))
                    else:self.assertEqual(calls,[0])
                    self.assertEqual(slots[slot],b"\0")
                finally:release.set()
                for row in (8,16):self.assertEqual(slots[pipe.take(row)][0],row)
                self.assertIsNone(pipe.pending)
                with self.assertRaises(ValueError):pipe.finish()
                for row in (24,32,40):self.assertEqual(slots[pipe.take(row)][0],row)
                self.assertEqual(pipe.finish(),(6,4 if ahead else 0))
                self.assertEqual(calls,[0,8,16,24,32,40])

    def test_errors_do_not_expose_stale_or_partial_bytes(self):
        for failure in ("short","error"):
            def fetch(row,slot):
                if row==8:
                    if failure=="error":raise OSError("device error")
                    return 2
                return 3
            with ThreadPoolExecutor(1) as worker:
                pipe=PairPipeline(worker.submit,fetch,3,groups=2,layers=1,ahead=True)
                with self.assertRaises(ValueError):pipe.take(8)
                pipe.take(0)
                with self.assertRaises(OSError):pipe.take(8)
                with self.assertRaises(ValueError):pipe.finish()
                with self.assertRaises(ValueError):pipe.take(8)
                pipe.drain()

    def test_abort_observes_outstanding_errors_and_never_reopens_the_forward(self):
        for failure in (False,True):
            issued=[]
            def fetch(row,slot):
                issued.append((row,slot))
                if row and failure:raise OSError("device error")
                return 2 if row else 3
            with ThreadPoolExecutor(1) as worker:
                pipe=PairPipeline(worker.submit,fetch,3,groups=3,layers=1,ahead=True)
                self.assertEqual(pipe.take(0),0)
                with self.assertRaisesRegex(OSError,"device error" if failure else "short outstanding"):
                    pipe.drain()
                self.assertIsNone(pipe.pending)
                pipe.drain()
                with self.assertRaises(ValueError):pipe.take(8)
                with self.assertRaises(ValueError):pipe.finish()
            self.assertEqual(issued,[(0,0),(8,1)])
