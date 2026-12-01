import unittest
import numpy as np


class HistoryContrast(unittest.TestCase):
    def test_three_way_outcomes_and_set_vs_order(self):
        from harpq.mc1_history_contrast import counts
        physical=np.array([[[0,1],[0,1],[1,2],[0,1],[1,2],[0,1]]])
        issued=np.array([[[0,1],[0,1],[0,1],[1,2],[0,1],[1,0]]])
        final=np.array([[[0,1],[1,2],[0,1],[0,1],[3,4],[1,0]]])
        out=counts(physical,issued,final)
        self.assertEqual(out['order'],dict(all_equal=1,only_final_differs=1,only_physical_differs=2,
                                           only_issued_differs=1,all_differ=1))
        self.assertEqual(out['set'],dict(all_equal=2,only_final_differs=1,only_physical_differs=1,
                                         only_issued_differs=1,all_differ=1))
        with self.assertRaises(ValueError):counts(physical,issued[...,:1],final)
