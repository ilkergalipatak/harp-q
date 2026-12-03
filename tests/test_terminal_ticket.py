from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest


class TerminalTicketTest(unittest.TestCase):
    def test_every_lane_must_name_the_admitted_middle_digest(self):
        from harpq.terminal_ticket import group_seals
        base=b'a'*32;middle=b'b'*32;tail=b'c'*32
        mi=(bytes(8)+base+middle+base)*3584;ti=(bytes(4)+tail+middle)*3584
        self.assertEqual(group_seals(mi,ti,8),(base+middle+tail)*8)
        bad=bytearray(ti);bad[15*68+36]^=1
        with self.assertRaises(ValueError):group_seals(mi,bytes(bad),8)

    def test_authenticate_original_terminal_scratch_and_hold_it_until_fence(self):
        from harpq.terminal_ticket import Stamp,Ticket,read_lease
        k=Stamp(1,0,0,0,983040,b's'*768);buf=bytearray(k.size);calls=[]
        def proof(v,row):self.assertIs(v,buf);calls.append(row)
        def exact(fd,bufs,off):self.assertIs(bufs[0],buf);return len(buf)
        with ThreadPoolExecutor(1) as pool:
            q=Ticket(pool.submit,lambda key:read_lease(key,2,buf,exact,proof),True,storage=buf)
            q.open(k);body=q.join(k)
            self.assertIs(body.obj,buf);self.assertTrue(body.readonly);self.assertEqual(calls,[0])
            q.release(k)
            with self.assertRaises(ValueError):body.tobytes()
            for fn in (lambda key:(key,memoryview(bytearray(key.size))),
                       lambda key:read_lease(key,2,buf,lambda *args:0,proof)):
                bad=Ticket(pool.submit,fn,False,storage=buf);bad.open(k)
                with self.assertRaises((ValueError,OSError)):bad.join(k)
                bad.abort()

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
