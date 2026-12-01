import unittest
from harpq.marian_capacity import cap_schedule, validate_admission, capacity_claim


class MarianCapacity(unittest.TestCase):
    def test_admission_requires_a_real_allocator_denial_at_the_requested_cap(self):
        cap=336<<20
        w=dict(limit=cap,free_before=8<<30,total=24<<30,free_after=7<<30,
               probe=[1<<20,cap+(1<<20),1<<20],outcomes=['ok','oom','ok'],
               backend='native',probe_ooms=1,run_ooms=1,peak=300<<20,reserved=320<<20,
               error='OutOfMemoryError',at='decode')
        validate_admission(w,cap,12,256)
        for bad in [dict(outcomes=['ok']*3),dict(run_ooms=0),dict(free_after=64),
                    dict(reserved=cap+1),dict(error=None),dict(at='host')]:
            with self.assertRaises(ValueError):validate_admission({**w,**bad},cap,12,256)

    def test_claim_requires_both_high_cap_controls(self):
        self.assertEqual([cap_schedule(i) for i in range(4)],
                         [('resident',336),('stream',336),('stream',448),('resident',448)])
        self.assertTrue(capacity_claim([False,True,True,True]))
        for states in [[True]*4,[False,True,True,False],[False,False,True,True]]:
            self.assertFalse(capacity_claim(states))
