import unittest


class PromptClockTests(unittest.TestCase):
    def test_separate_nonoverlapping_gpu_intervals(self):
        from harpq.k_prompt_clock import account
        rows=[["a",2,16,0,50,70,100],["b",3,16,200,230,240,380]]
        expected=[["a",2],["b",3]]
        self.assertEqual(account(rows,expected,420),{"expand_ns":80,"linear_ns":170,"count":2})
        for wrong in (rows[:1],rows[::-1],rows+[rows[0]], [rows[0],["b",3,16,90,110,130,140]],
                      [rows[0],["b",2,16,200,210,240,380]],[rows[0],["b",3,1,200,220,235,380]],
                      [rows[0],["b",3,16,200,230,220,380]]):
            with self.assertRaises(ValueError):account(wrong,expected,420)
        with self.assertRaises(ValueError):account(rows,expected,300)

    def test_invest_only_if_clock_is_representative_and_service_material(self):
        from harpq.k_prompt_clock import decision
        control=[7000.]*4
        v=lambda wall,spans:decision(control,[wall]*4,[spans]*4,1900)
        self.assertFalse(v(7100,500)["invest"])
        self.assertTrue(v(7100,750)["invest"])
        self.assertFalse(v(7400,3000)["representative"])
        self.assertTrue(v(7060,1950)["covers_prior_gap"])
        with self.assertRaises(ValueError):decision(control[:2],control,control,1900)
