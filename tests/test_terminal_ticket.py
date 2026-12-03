from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest


class TerminalTicketTest(unittest.TestCase):
    def test_only_one_verified_terminal_may_cross_parent_preparation(self):
        from harpq.terminal_ticket import Ticket, Stamp
        for early in (False,True):
            called=Event();k=Stamp(2,0,8,8*122880,983040,b's'*768)
            def read(key):called.set();return key,bytearray(key.size)
            with ThreadPoolExecutor(1) as pool:
                q=Ticket(pool.submit,read,early);q.open(k)
                if early:self.assertTrue(called.wait(3))
                else:self.assertFalse(called.is_set())
                with self.assertRaises(ValueError):q.idle()
                data=q.join(k);self.assertEqual(len(data),983040)
                with self.assertRaises(ValueError):q.idle()
                q.release(k);q.idle()
                with self.assertRaises(ValueError):q.open(k)

    def test_wrong_parent_extent_generation_or_payload_fails_closed(self):
        from dataclasses import replace
        from harpq.terminal_ticket import Ticket, Stamp
        k=Stamp(2,0,0,0,983040,b's'*768)
        for case in ('offset','layer','row','seals','generation','short','echo','duplicate','release','proof'):
            def read(key):
                if case=='proof':raise ValueError('bad checksum')
                return (replace(key,epoch=0) if case=='echo' else key),bytearray(key.size-(case=='short'))
            with ThreadPoolExecutor(1) as pool:
                q=Ticket(pool.submit,read,False)
                with self.assertRaises(ValueError):
                    q.open({'offset':replace(k,off=4096),'layer':replace(k,layer=1),'row':replace(k,row=1),
                            'seals':replace(k,seals=b'')}.get(case,k))
                    if case=='duplicate':q.open(k)
                    q.join(replace(k,epoch=3) if case=='generation' else k)
                    if case=='release':q.release(replace(k,seals=b'x'*768))
                q.abort()
                with self.assertRaises(ValueError):q.idle()
