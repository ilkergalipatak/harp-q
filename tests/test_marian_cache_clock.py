import unittest

from harpq.marian_cache_clock import order, visits, validate_sample, compare, timed_decoder


class MarianClockTests(unittest.TestCase):
    def test_device_work_finishes_before_timestamp_and_token_is_not_replayed(self):
        events=[];ticks=iter([120,145])
        def now():events.append("clock");return next(ticks)
        def step(t):events.append(t);return 11
        calls=[];f=timed_decoder(step,calls,lambda:events.append("sync"),now)
        self.assertEqual(f(7),11)
        self.assertEqual(events,["clock",7,"sync","clock"])
        self.assertEqual(calls,[[120,145]])

    def test_balanced_schedule_and_unscored_warmups_before_reversal(self):
        self.assertEqual([order(i) for i in range(9)],
                         ["zero","narrow","wide","narrow","wide","zero","wide","zero","narrow"])
        for period in range(9):
            warm, rows=visits(list(range(256)),period)
            self.assertEqual(warm,[0,1])
            self.assertEqual(rows,list(range(255,-1,-1) if period//3==1 else range(256)))
        for v in (-1,True,9):
            with self.assertRaises(ValueError):order(v)

    def test_clock_requires_nested_complete_ordered_calls_and_excludes_first(self):
        x={"begin":100,"end":200,"calls":[[115,135],[140,155],[160,180]]}
        self.assertEqual(validate_sample(x,3),(100,35,[15,20]))
        for z,n in [({**x,"end":179},3),({**x,"calls":[[110,130],[125,140],[150,160]]},3),
                    ({**x,"calls":[[115,115],[140,155],[160,180]]},3),(x,2),({**x,"begin":True},3)]:
            with self.assertRaises(ValueError):validate_sample(z,n)

    def test_pooled_by_call_not_mean_of_sentence_means_and_round_gate(self):
        # Three repeats, two docs; doc A has two unequal-length sentences.
        docs=["a","a","b","b"]
        base=[[(100,20,[20]*3),(100,20,[50]),(200,20,[50]),(100,20,[])] for _ in range(3)]
        arm=[[(80,18,[10]*3),(80,18,[40]),(160,18,[40]),(80,18,[])] for _ in range(3)]
        r=compare(base,arm,docs)
        self.assertTrue(r["pass"])
        self.assertAlmostEqual(r["sentence"]["mean_ratio"],.8)
        self.assertAlmostEqual(r["continuation"]["mean_ratio"],110/160)
        self.assertEqual(r["continuation"]["samples_per_arm"],15)
        self.assertEqual(r["docs"],2)
        self.assertEqual(compare(base,arm,docs),r)
        self.assertFalse(compare(base,[*arm[:2],base[2]],docs)["pass"])
        bad=[[*arm[0]],*arm[1:]];bad[0][0]=(80,18,[10])
        with self.assertRaises(ValueError):compare(base,bad,docs)
