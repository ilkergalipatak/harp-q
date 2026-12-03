import unittest
from harpq.live_extents import PhaseReader, phase_keys


class LiveExtentsTest(unittest.TestCase):
    def test_only_current_phase_and_no_gap_or_buffer_overrun(self):
        idx={(k,s):(off,4096,None) for s in (0,1) for k,off in enumerate((0,4096,8192,16384))}
        calls=[]
        def fetch(s,o,n):
            calls.append((s,o,n))
            return b"".join(bytes([s+o//4096+j])*4096 for j in range(n//4096))
        p=PhaseReader(8192,fetch,True)
        keys=phase_keys("split",0,4)
        p.begin(idx,keys)
        with self.assertRaises(ValueError):
            p.take(1,0,4096,4096)
        for k,s in keys:
            off,n,_=idx[k,s]
            self.assertEqual(p.take(k,s,off,n),bytes([s+off//4096])*4096)
        p.finish()
        self.assertEqual(len(calls),6)
        self.assertEqual(max(n for _,_,n in calls),8192)
        self.assertTrue(all(not (o <= 12288 < o+n) for _,o,n in calls))
        with self.assertRaises(ValueError):
            p.take(0,2,0,4096)
    def test_refinement_is_only_the_committed_nonresident_set(self):
        self.assertEqual(phase_keys("split",1,3,[False,True,False]),[(4,1)])
        self.assertEqual(phase_keys("split",0,3,[True,False,True]),[(0,2),(2,2)])
        self.assertEqual(phase_keys("seekable",0,3,[True,True,False],[True,False,False]),[(1,1)])
        self.assertEqual(phase_keys("seekable",1,3),[(3,0),(4,0),(5,0)])
    def test_fail_closed_at_every_boundary_and_short_read(self):
        p=PhaseReader(4096,lambda s,o,n:b"bad",True)
        ix={(0,1):(0,4096,None)}
        p.begin(ix,[(0,1)])
        with self.assertRaises(ValueError):
            p.finish()
        with self.assertRaises(ValueError):
            p.begin(ix,[])
        with self.assertRaises(OSError):
            p.take(0,1,0,4096)
    def test_single_control_uses_one_call_per_frame(self):
        calls=[]
        def fetch(s,o,n):
            calls.append(n)
            return bytes(n)
        p=PhaseReader(8192,fetch,False)
        ix={(k,0):(k*4096,4096,None) for k in range(2)}
        p.begin(ix,list(ix))
        for k,s in ix:
            p.take(k,s,*ix[k,s][:2])
        p.finish()
        self.assertEqual(calls,[4096,4096])
