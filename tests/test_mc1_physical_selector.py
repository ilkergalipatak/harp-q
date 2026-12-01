import unittest
from pathlib import Path
import sys
import numpy as np
from harpq.qscan import check_queue

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class PhysicalSelector(unittest.TestCase):
    def test_only_an_exact_adjacent_set_at_the_same_layer_can_skip_io(self):
        current=np.tile(np.arange(472,dtype='u2'),(32,1));before=current.copy()
        before[0]=before[0,::-1];before[1:,0]=472
        miss=[[j,1,1,1,472*4096,1] for j in range(32)]
        observed=[[0,0,0,0,0,0],*miss[1:]]
        self.assertEqual(check_queue(current,observed,resident_previous=before),[31*472*4096]*2+[31])
        for rows,prior in [(miss,before),(observed,None),([observed[0],[1,0,0,0,0,0],*miss[2:]],before)]:
            with self.assertRaises(ValueError):check_queue(current,rows,resident_previous=prior)

    def test_only_registered_selector_and_roles(self):
        from harpq.mc1_physical_selector import policy
        self.assertEqual(policy('fixed-reload'),('staticmicro',False))
        self.assertEqual(policy('fixed-retain'),('staticmicro',True))
        self.assertEqual(policy('dynamic-retain'),('micro',True))
        with self.assertRaises(ValueError):policy('auto')

    def test_measured_queue_bill_separates_reads_submissions_and_h2d(self):
        from audit_mc1_physical_selector import phase
        self.assertEqual(phase([100,80],[4,4],[[0,2,1,2,8192,2],[0,0,0,0,0,0]],8296),
            dict(file_h2d=[8296,8276],read_requests=2,completions=2,submissions=1,
                 hits=1,misses=1,guest_read_bytes=8296))
        with self.assertRaises(ValueError):phase([100,80],[4,4],[[0,2,1,2,8192,1]],8296)
