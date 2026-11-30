import unittest
from harpq.granite_projection_probe import budgets


class ExpertProjectionBudgetTests(unittest.TestCase):
    def test_cost_uses_separate_direction_frames_and_actual_bf16_dimensions(self):
        self.assertEqual(budgets("bf16"),(576<<20,576<<20))
        self.assertEqual(budgets("w6"),(252<<20,220*2**20+2**19))
        base=budgets("w6")
        self.assertEqual(tuple(l+r-b for l,r,b in zip(budgets("input_bf16"),budgets("output_bf16"),base)),
                         budgets("bf16"))
        self.assertGreater(budgets("input_bf16")[0],budgets("output_bf16")[0])
        with self.assertRaises(ValueError):budgets("different")
