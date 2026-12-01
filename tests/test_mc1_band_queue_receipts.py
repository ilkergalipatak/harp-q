import unittest
from harpq.mc1_band_queue_receipts import ranges,check_bill


class QueueReceipt(unittest.TestCase):
    def test_holes_are_not_charged_and_native_completions_must_match(self):
        r=ranges([1,2,4],4096)
        self.assertEqual(r,[[16384,8192],[28672,4096]])
        bill=dict(submit_calls=1,max_batch=2,sqes=2,wait_calls=1,cqes=2,bytes=12288,
                  trace=[[16384,8192,8192],[28672,4096,4096]])
        check_bill(bill,r,64)
        for damaged in [dict(trace=[[16384,8192,8192],[24576,4096,4096]]),
                        dict(cqes=1),dict(bytes=12287),dict(max_batch=1),dict(submit_calls=True)]:
            with self.assertRaises(ValueError):check_bill({**bill,**damaged},r,64)
        with self.assertRaises(ValueError):check_bill(bill,r,1)
        with self.assertRaises(ValueError):ranges([0,2,2],4096)
