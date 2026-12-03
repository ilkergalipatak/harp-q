import unittest


class ProofWindowTest(unittest.TestCase):
    def test_only_time_after_base_and_before_middle_demand_can_hide_the_middle(self):
        from harpq.middle_window import bound
        # First proof fits entirely in the gap; the second fits only partly.
        rows=[('verify',0,0,2,5),('verify',0,1,12,15),('verify',8,0,18,20),('verify',8,1,21,27)]
        self.assertEqual(bound(rows,2),(9,8,4,1))
        for bad in (rows[:-1],rows+rows[:1],rows[:-1]+[('verify',8,1,19,27)]):
            with self.assertRaises(ValueError):bound(bad,2)
