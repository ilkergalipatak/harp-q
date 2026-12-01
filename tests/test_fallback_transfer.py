import unittest
import numpy as np
from harpq.fallback_transfer import transfer

class Transfer(unittest.TestCase):
    def test_internal_gain_does_not_override_external_margin(self):
        x=np.ones((64,64))
        g=transfer(x,x+.01,x-.03)
        self.assertTrue(g['internal']);self.assertFalse(g['against_q4']);self.assertFalse(g['advance'])
        self.assertTrue(transfer(x,x+.01,x-.001)['advance'])
        self.assertFalse(transfer(x,x,x+.1)['advance'])
        with self.assertRaises(ValueError):transfer(x,x[:32],x)
