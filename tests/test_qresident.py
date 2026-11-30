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

    def test_cold_comparator_needs_zero_resident_pages_and_real_scope(self):
        from harpq.qresident import cold_scope
        import json
        info=dict(host_cap=4<<30,swap_cap=0,host_peak=3<<30,oom_kill=0,oom=0,
                  child_input_blocks=100,start_to_exit_ns=12)
        log="llama\nHARPQ_SCOPE "+json.dumps(info)+"\n"
        self.assertEqual(cold_scope(log,[1066514,0]),info)
        for text,pages in ((log,[1066514,1]),(log+log,[1066514,0]),("",[1066514,0]),
                           (log.replace('"oom": 0','"oom": 1'),[1066514,0])):
            with self.assertRaises(ValueError):cold_scope(text,pages)

    def test_dma_geometry_skips_gpu_prefix_not_its_requested_residual(self):
        from harpq.qresident import dma_plan
        from harpq.anchor_packets import frame_size
        meta=dict(shape=[128,4096],size=[frame_size(4096,s) for s in range(4)])
        keys=("layer.gate_proj","layer.up_proj")
        ix={k:meta for k in keys};plan={k:2 for k in keys}
        slots={keys[1]:("gpu",0,270336)}
        self.assertEqual(dma_plan(ix,plan,slots,keys,False),[270336])
        self.assertEqual(dma_plan(ix,plan,slots,keys,True),[8192,270336,472*4096])
        with self.assertRaises(ValueError):dma_plan(ix,plan,slots,keys[::-1][:1],True)
