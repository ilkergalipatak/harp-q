import unittest


class ColdDownTest(unittest.TestCase):
    def test_per_layer_minimum_not_min_of_sums_and_no_decode_tail_credit(self):
        from harpq.cold_down_screen import cost
        rows=[(0,90,0,10,True),(1,10,12,102,True)]
        v=cost(rows,350,False,layers=2)
        self.assertEqual(v['cover_ns'],20);self.assertTrue(v['qualifies'])
        self.assertFalse(cost(rows,400,False,layers=2)['qualifies'])
        self.assertFalse(cost(rows,350,True,layers=2)['qualifies'])
        self.assertFalse(cost([rows[0],(1,10,12,102,False)],350,False,layers=2)['qualifies'])
        for bad in (rows[:1],[rows[0],(1,10,8,100,True)],list(reversed(rows))):
            with self.assertRaises(ValueError):cost(bad,350,False,layers=2)
