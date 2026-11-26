from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_head_reinvest import traffic


class HeadPlacementTests(unittest.TestCase):
    def test_native_counters_exclude_the_head_and_rows_and_must_reconcile(self):
        def step(head):
            s=dict(completed=8192,charged=8192,row_io=dict(charged=4096),combined_charged=12288)
            if head:s.update(head_io=dict(charged=head),combined_charged=12288+head)
            return s
        result=dict(traffic={p:dict(ssd_physical=n*8192,weight_h2d=n*6000) for p,n in [('prompt',1),('decode',3)]},
                    read_steps=[step(4096) for _ in range(4)],embedding_rows=dict(h2d_bytes=7*16384),
                    output_head=dict(h2d_bytes=4*4096))
        out=traffic(result)
        self.assertEqual(out['decode']['aligned_per_forward'],16384)
        self.assertEqual(out['decode']['h2d_per_forward'],6000+16384+4096)
        self.assertEqual(out['prompt']['h2d_per_forward'],6000+65536+4096)
        result['traffic']['decode']['ssd_physical']-=1
        with self.assertRaises(ValueError):traffic(result)
