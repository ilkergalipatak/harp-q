import unittest
import numpy as np
from harpq.v4_serial_control import reduce_steps


class SerialControlTest(unittest.TestCase):
    def test_six_matching_positions_and_argmax(self):
        x=np.zeros((22,32000),'<f4');x[:,17]=1
        rows=[(i,17,(i+1)*1000000) for i in range(22)]
        self.assertEqual(reduce_steps(rows,x),[19.5,21.75])
        for bad in (rows[1:],rows[:-1]+[(21,0,22)],rows[:-1]+[(21,17,0)],rows[::-1]):
            with self.assertRaises(ValueError):reduce_steps(bad,x)
