import unittest
from harpq.prefill_evidence import verify_packets, timing_pairs


class PrefillTests(unittest.TestCase):
    def test_one_cold_read_and_identical_decode_not_an_average(self):
        def step(phase, rows, b):
            return dict(phase=phase, rows=rows, calls=224, counts=dict(requests=2, chunks=2,
                        ssd_physical=b, weight_h2d=b, status_d2h=12))
        cold, warm = step('prompt',1,16), step('prompt',1,12)
        decode = [step('decode',1,12)]*3
        serial = [cold]+[warm]*3+decode
        grouped = [step('prompt',4,16)]+decode
        r=verify_packets(serial,grouped,224)
        self.assertEqual(r['serial_prompt']['ssd_physical'],52)
        self.assertEqual(r['group_prompt']['ssd_physical'],16)
        for bad in ([step('prompt',4,15)]+decode, [grouped[0]]+decode[:2]+[step('decode',1,13)],
                    [dict(grouped[0],rows=3)]+decode, grouped[:-1]):
            with self.assertRaises(ValueError): verify_packets(serial,bad,224)

    def test_each_matched_timing_must_pass_not_just_the_median(self):
        self.assertTrue(timing_pairs([5,6,5],[3,3,3])['passed'])
        self.assertFalse(timing_pairs([5,6,5],[4.1,3,3])['passed'])
        for x in ([5,6],[5,0,5],[5,float('nan'),5]):
            with self.assertRaises(ValueError): timing_pairs(x,[3,3,3])
