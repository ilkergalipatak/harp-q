import unittest


class RenewedClockTest(unittest.TestCase):
    def panel(self, early):
        return {r:{m:([early]+[100]*8 if m=='early' else [1000]+[100]*8)
                   for m in ('base','serial','early')} for r in range(48,64)}

    def test_two_periods_not_pooled_and_gates_strict(self):
        from harpq.renewed_clock import decision
        result=decision([self.panel(700),self.panel(850)])
        self.assertFalse(result['prefill_pass'])  # exactly 15% is not more than 15%
        self.assertTrue(result['request_pass'])
        self.assertEqual(result['periods'][0]['vs']['base']['request_wins'],16)
        x=self.panel(700)
        for r in x:x[r]['early'][-1]=101
        v=decision([self.panel(700),x])
        self.assertTrue(v['prefill_pass']);self.assertFalse(v['request_pass'])
        for m in ('base','serial'):
            self.assertGreater(v['periods'][1]['vs'][m]['decode_p95_change_pct'],0)

    def test_incomplete_or_invalid_inputs_rejected(self):
        from harpq.renewed_clock import decision
        for change in ('missing','short','negative','nan'):
            x=self.panel(600)
            if change=='missing':del x[48]
            elif change=='short':x[48]['base'].pop()
            elif change=='negative':x[48]['early'][2]=-1
            else:x[48]['early'][0]=float('nan')
            with self.assertRaises(ValueError):decision([x,x])

    def test_twelve_prefill_wins_do_not_rescue_a_losing_half(self):
        from harpq.renewed_clock import decision
        x=self.panel(500)
        for row in range(56,64):x[row]['early'][0]=999 if row<60 else 1050
        v=decision([x,x])['periods'][0]['vs']['base']
        self.assertEqual(v['prefill_wins'],12)
        self.assertLess(v['prefill_change_pct'],-15)
        self.assertLess(v['half_prefill_saving_ms'][1],0)
        self.assertFalse(v['prefill_pass'])
