from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest


class MiddleTicketTest(unittest.TestCase):
    def test_only_current_authenticated_slot_can_be_consumed_once(self):
        from harpq.middle_ticket import MiddleTicket
        key=(0,8,1,1,1);buf=bytearray(b'healthy');started=Event();release=Event()
        for early in (False,True):
            started.clear();release.clear()
            def check(k,b):
                self.assertEqual(k,key);self.assertIs(b,buf)
                started.set()
                if not release.wait(3):raise TimeoutError()
            with ThreadPoolExecutor(1) as pool:
                ticket=MiddleTicket(pool.submit,check,early)
                try:
                    ticket.open(key,buf)
                    if early:self.assertTrue(started.wait(3))
                    else:self.assertFalse(started.is_set())
                    with self.assertRaises(ValueError):ticket.boundary()
                finally:release.set()
                ticket.take(key,buf);ticket.boundary()
                with self.assertRaises(ValueError):ticket.open(key,buf)
                with self.assertRaises(ValueError):ticket.take(key,buf)

    def test_stale_or_substituted_ticket_fails_closed_and_abort_joins(self):
        from harpq.middle_ticket import MiddleTicket
        key=(1,0,0,448,1);buf=bytearray(4)
        for bad in [(0,0,0,0,1),(1,8,1,449,1),(1,0,0,448,2),key]:
            with ThreadPoolExecutor(1) as pool:
                done=Event();ticket=MiddleTicket(pool.submit,lambda k,b:done.set(),True)
                ticket.open(key,buf)
                with self.assertRaises(ValueError):ticket.take(bad,bytearray(buf) if bad==key else buf)
                ticket.abort();self.assertTrue(done.is_set())
                with self.assertRaises(ValueError):ticket.open(key,buf)

    def test_native_failure_is_observed_even_on_abort(self):
        from harpq.middle_ticket import MiddleTicket
        def fail(k,b):raise ValueError('damaged middle')
        for consume in (True,False):
            with ThreadPoolExecutor(1) as pool:
                t=MiddleTicket(pool.submit,fail,True);key=(0,0,0,0,1);buf=bytearray(4)
                t.open(key,buf)
                with self.assertRaisesRegex(ValueError,'damaged middle'):
                    if consume:t.take(key,buf)
                    else:t.abort()
                with self.assertRaises(ValueError):t.boundary()
