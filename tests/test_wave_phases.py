import unittest


class WavePhasesTest(unittest.TestCase):
    def test_bind_each_timing_to_its_actual_paired_and_terminal_bill(self):
        from harpq.wave_phases import observed_bill
        p=8*3735552;t=2*983040
        self.assertEqual(observed_bill([p+t,10],[p,8],[t,2]),(2,t))
        self.assertEqual(observed_bill([p,8],[p,8],[0,0]),(0,0))
        for q in (([p,10],[p,8],[t,2]),([p+t,8],[p,8],[t,2]),
                  ([p+4096,9],[p,8],[4096,1]),([p+t,10],[p-1,8],[t+1,2])):
            with self.assertRaises(ValueError):observed_bill(*q)
