import unittest
from harpq.projection_clock import classify

class ComparableLayer(unittest.TestCase):
    def test_first_order_savings_must_recur_in_second_at_both_byte_budgets(self):
        a={'same_tier':True,'host_ns':-2.,'file_bytes':-4,'h2d_bytes':-3}
        self.assertEqual(classify(a,a),(True,True))
        for key,value in [('same_tier',False),('host_ns',0.),('h2d_bytes',1),('file_bytes',1)]:
            b=dict(a);b[key]=value;self.assertEqual(classify(a,b),(True,False))
