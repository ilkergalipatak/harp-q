import unittest
from harpq.memory_envelope import measured_intervals


class EnvelopeTests(unittest.TestCase):
    def test_actual_io_and_each_decode_separated(self):
        events=[[i,t,10,20,30+5*i] for i,t in enumerate([4,2,0,1])]
        r=measured_intervals(events,[100,200,240,320,320],[0,2,0],10)
        self.assertEqual(r['decode_read_bytes'],[40,80,0])
        self.assertEqual(r['prefill_read_bytes'],100)
        self.assertEqual(r['launch_to_token_ns'],20)
        for ev,io,probe in [(events[:-1],[100]*5,[0,2,0]),(events,[3,2,4,5,8],[0,2,0]),
                            (events,[0]*5,[0,0,0]),([events[1]]*4,[0]*5,[0,2,0])]:
            with self.assertRaises(ValueError):measured_intervals(ev,io,probe,10)
