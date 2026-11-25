import unittest
from harpq.prompt_windows import prompt_windows


class PromptWindowsTests(unittest.TestCase):
    def test_short_long_and_exact_context_boundary(self):
        self.assertEqual(prompt_windows(1,8,4,4), ((0,1),))
        self.assertEqual(prompt_windows(17,8,4,20), ((0,8),(8,16),(16,17)))
        self.assertEqual(prompt_windows(4,1,1,4), ((0,1),(1,2),(2,3),(3,4)))

    def test_refuse_truncation_empty_or_unknown_precision_span(self):
        for args in [(0,8,4,10),(9,4,4,11),(1,9,1,8),(1,0,1,8),(1,1,0,8),(1,True,1,8)]:
            with self.assertRaises(ValueError): prompt_windows(*args)
