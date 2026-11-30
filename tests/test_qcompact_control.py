import unittest

from harpq.qcompact_control import parse_steps


class ExternalFixedTest(unittest.TestCase):
    def test_requires_both_complete_histories_in_requested_order(self):
        ids=[list(range(12)),list(range(25,37))]
        rows=[f"{lane} {pos} {i} 9 120" for lane,seq in enumerate(ids) for pos,i in enumerate(seq)]
        result=parse_steps("\n".join(rows),ids)
        self.assertEqual(result[1][-1],dict(ns=120,next=9,input=36))
        for bad in (rows[:-1],rows[::-1],rows[:1]*24,[r.replace(" 120"," 0") for r in rows]):
            with self.assertRaises(ValueError):parse_steps("\n".join(bad),ids)
