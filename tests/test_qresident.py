from hashlib import sha256
import unittest
from harpq.qresident import catalog,verify_row,capacity
from io import BytesIO

class ResidentTest(unittest.TestCase):
    def test_indices_bind_the_complete_parent_and_requested_row(self):
        data=b"a"*8+b"b"*8
        table=catalog(BytesIO(data),2,8,sha256(data).hexdigest())
        self.assertEqual(verify_row(table,1,b"b"*8,8),b"b"*8)
        for i,body in ((0,b"b"*8),(1,b"b"*7),(-1,b"a"*8),(2,b"a"*8)):
            with self.assertRaises(ValueError):verify_row(table,i,body,8)
        for wrong in (data[:-1],data+b"x",data[::-1]):
            with self.assertRaises(ValueError):catalog(BytesIO(wrong),2,8,sha256(data).hexdigest())
    def test_replacement_never_spends_more_than_freed_fp32_weight(self):
        for k in ("small","large"):
            g,r,cap=capacity(k,"full")
            h,s,cap2=capacity(k,"row")
            self.assertEqual(s,r);self.assertEqual(cap,cap2)
            self.assertEqual(r,2048<<20)
            self.assertTrue(0<h-g<32000*4096*4)
        with self.assertRaises(ValueError):capacity("zero","row")

    def test_peak_evidence_rejects_oom_and_unbounded_host(self):
        from harpq.qresident import check_memory
        g,r,cap=capacity("small","row")
        rec=dict(peak_reserved=cap,gpu_allocated_peak=cap-4096,gpu_allocator_cap=cap,
                 pool={"gpu":g,"ram":r},host_cap=4<<30,host_peak=r+4096,swap_cap=0,
                 memory_events={"oom":0,"oom_kill":0})
        check_memory(rec,"small","row")
        for wrong in (dict(host_cap=8<<30),dict(peak_reserved=cap+1),dict(host_peak=0),
                      dict(memory_events={}),dict(memory_events={"oom":1,"oom_kill":0})):
            with self.assertRaises(ValueError):check_memory(dict(rec,**wrong),"small","row")
