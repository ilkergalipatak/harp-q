from unittest import TestCase

from harpq.k_lookahead import OneAhead
from harpq.k_stall import account, cold_service


class StallTests(TestCase):
    def test_exposed_work_is_the_intersection_not_the_service_time(self):
        frames=[["a",0,4096,12,20,30],["a",1,8192,32,46,50]]
        jobs=[["a",10,53,28,57]]
        self.assertEqual(account(frames,jobs,[("a",[4096,8192])]),
                         dict(bundles=1,frames=2,bytes=12288,read=22,verify=14,
                              read_wait=14,verify_wait=6,other_wait=9,wait=29))
        self.assertEqual(account(frames,[["a",10,53,54,56]],[("a",[4096,8192])])["other_wait"],2)

    def test_no_disk_and_invalid_intervals(self):
        self.assertFalse(any(account([],[],[]).values()))
        for frames,jobs in (([],[["a",10,25,11,28]]),
                            ([["a",0,4096,12,23,20]],[["a",10,25,11,28]]),
                            ([["a",0,4096,12,15,20]],[["a",10,25,11,23]]),
                            ([["a",1,4096,12,15,20]],[["a",10,25,11,28]])):
            with self.assertRaises(ValueError):account(frames,jobs,[("a",[4096])])

    def test_prefill_service_does_not_invent_demand_or_allow_overlapping_frames(self):
        rows=[["a",0,4096,10,12,15],["a",1,4096,16,17,21]]
        expected=[("a",[4096,4096])]
        self.assertEqual(cold_service(rows,expected),dict(frames=2,bytes=8192,read=3,verify=7))
        rows[1][3]=14
        with self.assertRaises(ValueError):cold_service(rows,expected)

    def test_worker_callback_and_wait_counter_use_identical_clock_edge(self):
        logs=[]
        with OneAhead(lambda n,d:([b"x"],4096)) as q:
            q.observe=lambda *v:logs.append(v)
            q.begin([("a",1)]);q.take("a",1);q.end()
            name,start,end,demand,resume=logs[0]
            self.assertEqual((name,end-start,resume-demand),("a",q.work,q.wait))
