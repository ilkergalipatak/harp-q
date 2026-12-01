import unittest
from harpq.mc1_delayed import ack,frame
from harpq.two_ready import encode_pair


class LateClock(unittest.TestCase):
    def test_first_request_cost_is_additive_even_when_other_gaps_improve(self):
        from harpq.mc1_service_cost import service_metrics
        v=service_metrics(20,43,[[30,40,80,100],[60,70,90,110]])
        self.assertEqual(v['ms_to_both']*1e6,90)
        self.assertEqual(v['first_components_ns'],[10,10,40,20])
        self.assertEqual(v['ttft_ns'],[10,17])
        self.assertEqual(sum(v['first_components_ns']),v['completion_ns'][0])
        self.assertEqual(v['completion_ns'][1]+43,110)
        with self.assertRaises(ValueError):service_metrics(20,39,[[30,40,80,100],[60,70,90,110]])

    def test_parent_clock_starts_second_lane_at_its_write_not_ready_or_ack(self):
        from harpq.mc1_late_clock import timing
        a,b=list(range(16)),list(range(20,36))
        labels=[ack(0,a),'READY','TOKEN 0 0 31','TOKEN 0 1 32',ack(1,b),
                'TOKEN 1 0 30','TOKEN 1 1 31','TOKEN 0 2 33','TOKEN 1 2 33',
                'TOKEN 0 3 34','TOKEN 1 3 35']
        wire=encode_pair([a,b]);raw=dict(request=wire,rc=0,launch=0,
            writes=[[frame(0,a),5,7],[frame(1,b),43,45]],
            events=[[f'{s} {10*j+9}',10*j+10] for j,s in enumerate(labels)])
        t=timing(raw,wire,'paired')
        self.assertEqual((t['makespan_ns'],t['ttft_ns'],t['completion_ns']),(90,[10,17],[80,67]))
        self.assertEqual(t['itl_ns'],[[10,40,20],[10,20,20]])
        self.assertEqual(t['first_lane_stall_ns'],40)
        raw['writes'][1][1]=39
        with self.assertRaises(ValueError):timing(raw,wire,'paired')

    def test_gate_uses_matched_orders_integer_bounds_and_first_lane_cost(self):
        from harpq.mc1_late_clock import gate
        a=[(100,89,50,55),(100,91,50,55)]
        self.assertTrue(gate(a)['passes'])
        for b in ([(100,80,50,50),(100,100,50,50)],
                  [(100,89,50,56),(100,91,50,55)],[(100,91,50,55)]*2):
            self.assertFalse(gate(b)['passes'])
        with self.assertRaises(ValueError):gate(a[:1])
