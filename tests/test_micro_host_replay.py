import unittest
from harpq.qsmall import verify_scope

class MicroHostScopeTests(unittest.TestCase):
    def test_matching_nonoverlapping_scope_not_exit_code_alone(self):
        start=dict(scope="run-one.scope",begin=8,cap=2<<30,swap=0,events={"oom":0,"oom_kill":0})
        end=dict(start,end=30,rc=0,peak=1<<30,status="finished")
        self.assertEqual(verify_scope(start,end,2,7,set()),"finished")
        for changed in (dict(cap=4<<30),dict(begin=9),dict(swap=512),dict(peak=0),dict(end=7),
                        dict(status="finished",rc=-9),dict(events={"oom":0})):
            with self.assertRaises((KeyError,ValueError)):verify_scope(start,dict(end,**changed),2,7,set())
        for prev,used in ((10,set()),(0,{"run-one.scope"})):
            with self.assertRaises(ValueError):verify_scope(start,end,2,prev,used)
