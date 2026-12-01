import copy
from io import StringIO
import sys
import unittest

from harpq.two_ready import encode_pair


class LateRequest(unittest.TestCase):
    prompts=[list(range(16)),list(range(20,36))]

    def test_second_prompt_is_absent_until_release_and_catches_up_before_sharing(self):
        from harpq.mc1_delayed import LateLanes
        for mode,roster in [('paired',[[0],[0],[1],[1],[0,1],[0,1]]),
                            ('serial',[[0]]*4+[[1]]*4)]:
            m=LateLanes(self.prompts[0]);self.assertIsNone(m.prompts[1])
            with self.assertRaises(ValueError):m.admit(self.prompts[1])
            for j,expected in enumerate(roster):
                if j==2:m.admit(self.prompts[1])
                active=m.next(mode);self.assertEqual([i for i,_ in active],expected)
                self.assertEqual(len({len(m.tokens[i]) for i,_ in active}),1)
                for i,_ in active:m.accept(i,41+i)
            self.assertEqual(m.next(mode),[])
            with self.assertRaises(ValueError):m.admit(self.prompts[1])

    def test_frames_are_canonical_and_lane_bound(self):
        from harpq.mc1_delayed import frame,receive
        req=frame(0,self.prompts[0])
        self.assertEqual(receive(StringIO(req),0),self.prompts[0])
        for v in [req[:-1],req.replace('0:', '1:',1),req.replace(',',', ',1),'0:[]\n']:
            with self.assertRaises(ValueError):receive(StringIO(v),0)

    def test_both_measured_bills_and_the_two_saved_traversals_are_required(self):
        from harpq.mc1_delayed import compare_bills
        s=dict(file_h2d=[120,140],traversals=8,optional=16,embedding=4,
               guest=120,exact=[True,True],tokens=8,mc1_projections=256,mandatory=[100,120])
        p=dict(s,file_h2d=[95,110],traversals=6,guest=95,mandatory=[75,90])
        offsets=[None,None,dict(file_h2d=[95,110],traversals=6),None,dict(file_h2d=[120,140],traversals=8)]
        self.assertTrue(compare_bills(s,p,offsets)['advance'])
        for bad in [dict(p,file_h2d=[94,110],mandatory=[74,90]),dict(p,tokens=7),
                    dict(p,mc1_projections=192),dict(p,traversals=4),dict(p,guest=121)]:
            self.assertFalse(compare_bills(s,bad,offsets)['advance'])

    def test_live_pipe_does_not_get_second_prompt_before_token_two(self):
        from harpq.mc1_delayed import observe,verify
        child="""import os,select,sys,time
from harpq.mc1_delayed import ack,receive
def emit(v):print(v,time.monotonic_ns(),flush=True)
a=receive(sys.stdin,0);emit(ack(0,a));emit('READY')
assert not select.select([0],[],[],0)[0]
emit('TOKEN 0 0 37')
assert not select.select([0],[],[],0)[0]
emit('TOKEN 0 1 38');b=receive(sys.stdin,1);assert sys.stdin.read()==''
emit(ack(1,b))
for i,j in [(1,0),(1,1),(0,2),(1,2),(0,3),(1,3)]:emit(f'TOKEN {i} {j} 39')
"""
        wire=encode_pair(self.prompts)
        r=observe([sys.executable,'-c',child],wire,'paired')
        self.assertEqual(verify(r,wire,'paired')['tokens'],[[37,38,39,39],[39]*4])
        early=copy.deepcopy(r);early['writes'][1][1]=r['events'][2][1]
        with self.assertRaises(ValueError):verify(early,wire,'paired')
        wrong=copy.deepcopy(r);wrong['events'][4][0]=wrong['events'][0][0]
        with self.assertRaises(ValueError):verify(wrong,wire,'paired')
