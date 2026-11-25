import unittest

from harpq.row_clock import cases,clock_metrics,decision,expected_history


class RowClockTests(unittest.TestCase):
    def test_prompt_tail_and_eos_are_not_fed_twice(self):
        self.assertEqual(expected_history(list(range(9)),[7,2]),[list(range(8)),[8],[7]])
        self.assertEqual(expected_history(list(range(8)),[2]),[list(range(8))])

    def test_matched_order_and_unique_arms(self):
        c=cases()
        self.assertEqual(len(c),len(set(c)))
        self.assertEqual(len(c),16)
        for prompt in range(2):
            for host in (2,4):
                lanes=[[l for i,h,r,l in c if (i,h,r)==(prompt,host,rep)] for rep in (0,1)]
                self.assertCountEqual(lanes[0],['resident','reinvest'])
                self.assertEqual(lanes[0],lanes[1][::-1])
        for a,b in zip(c[::2],c[1::2]):self.assertEqual(a[:3],b[:3])

    def test_external_clock_rejects_short_non_eos_and_split_events(self):
        events=[[1,7,120],[2,8,150],[3,2,190]]
        self.assertEqual(clock_metrics(100,events,[7,8,2]),dict(first=20,last=90,gap=35))
        self.assertIsNone(clock_metrics(100,[[1,2,110]],[2])['gap'])
        for bad in (events[:-1],[[1,7,101],[2,8,100],[3,2,190]],[[1,7,120],[1,8,150],[3,2,190]]):
            with self.assertRaises(ValueError):clock_metrics(100,bad,[7,8,2])

    def test_win_requires_all_four_pairs_and_five_percent(self):
        self.assertTrue(decision([.06,.04,.06,.04])['passed'])
        for bad in ([.15,-.01,.15,.15],[.03]*4,[None,.2,.2,.2]):
            self.assertFalse(decision(bad)['passed'])
