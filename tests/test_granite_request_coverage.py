import unittest
import numpy as np
from harpq.granite_rtn_wire import projection_bill


class Coverage(unittest.TestCase):
    def test_resident_prefix_and_later_tail_are_one_union_but_repeat_is_billed(self):
        from harpq.granite_coverage import request
        ids=np.tile(np.arange(8),(64,24,1));ids[1:,:,:4]=[2,3,0,1]
        raw=np.zeros((64,24,8,2,8),dtype='i8')
        raw[...,1]=np.arange(8)[None,None,:,None]
        for j,part in enumerate(('input','output')):
            base=projection_bill(part,3)[0];full=projection_bill(part,4)[0]
            raw[0,:,:2,j,5]=full;raw[0,:,2:,j,5]=base
            raw[1:,:,2:4,j,5]=full-base
        x=request(ids,raw)
        self.assertEqual(x[0,:2].tolist(),[192,48]);self.assertEqual(x[1,:2].tolist(),[192,96])
        self.assertEqual(x[0,2],x[0,3]);self.assertEqual(x[1,2],x[1,3])
        self.assertEqual(x[63,2],x[1,2]);self.assertGreater(x[63,3],x[1,3])
        raw[0,0,0,:,5]=0
        with self.assertRaises(ValueError):request(ids,raw)
