from threading import Event, current_thread
import unittest

from harpq.k_lookahead import OneAhead


class OneAheadTests(unittest.TestCase):
    def test_only_one_needed_bundle_starts_and_owner_must_consume_in_order(self):
        started,release=Event(),Event();visits=[]
        def load(n,depth):
            visits.append((n,depth,current_thread().name))
            if n=="first":
                started.set()
                if not release.wait(2):raise AssertionError("worker timed out")
            return [bytes(depth)],4096
        with OneAhead(load) as q:
            q.begin([("first",2),("last",1)])
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual([c[0] for c in visits],["first"])
                with self.assertRaises(ValueError):q.take("last",1)
            finally:release.set()
            self.assertEqual(q.take("first",2),([bytes(2)],4096))
            self.assertEqual(q.take("last",1),([bytes(1)],4096))
            q.end()
            self.assertTrue(all(t[2]!=current_thread().name for t in visits))
            self.assertEqual(q.stats()["jobs"],2)
            self.assertEqual(q.stats()["peak_bundle"],2)
            q.reset();q.begin([]);q.end()
            self.assertEqual(q.stats()["jobs"],0)

    def test_bad_packet_propagates_without_sending_it_or_starting_the_next(self):
        called=[]
        def load(n,d):
            called.append(n);raise ValueError("integrity failure")
        with OneAhead(load) as q:
            q.begin([("bad",1),("later",1)])
            with self.assertRaisesRegex(ValueError,"integrity"):q.take("bad",1)
            self.assertEqual(called,["bad"])
