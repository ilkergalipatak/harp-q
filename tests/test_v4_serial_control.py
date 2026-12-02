import unittest
import numpy as np
from harpq.v4_serial_control import reduce_steps


class SerialControlTest(unittest.TestCase):
    def test_long_history_requires_all_64_in_order(self):
        x=np.zeros((64,32000),'f4');rows=[(i,0,1000000*(i+1)) for i in range(64)]
        self.assertEqual(reduce_steps(rows,x,positions=64),[40.5,61.65])
        for invalid in (rows[:22],rows[::-1],rows+rows):
            with self.assertRaises(ValueError):reduce_steps(invalid,x,positions=64)

    def test_six_matching_positions_and_argmax(self):
        x=np.zeros((22,32000),'<f4');x[:,17]=1
        rows=[(i,17,(i+1)*1000000) for i in range(22)]
        self.assertEqual(reduce_steps(rows,x),[19.5,21.75])
        for bad in (rows[1:],rows[:-1]+[(21,0,22)],rows[:-1]+[(21,17,0)],rows[::-1]):
            with self.assertRaises(ValueError):reduce_steps(bad,x)
