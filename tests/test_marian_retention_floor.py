from functools import lru_cache
from itertools import combinations,product
import unittest
from harpq.marian_band_cache import FRAME_PAIR,CODE


def exact(trace,cap,bypass=True):
    @lru_cache(None)
    def solve(i,state):
        if i==len(trace):return 0
        b=trace[i];pool=sorted(set(state)|{b})
        return (b not in state)+min(solve(i+1,s) for s in combinations(pool,min(cap,len(pool)))
                                    if bypass or b in s)
    return solve(0,())


class Retention(unittest.TestCase):
    def test_earliest_next_use_matches_exhaustive_retain_or_bypass(self):
        from harpq.marian_retention_floor import minimum
        for seq in product(range(3),repeat=5):
            for cap in range(4):
                self.assertEqual(minimum(seq,cap),exact(seq,cap))
        self.assertEqual(minimum([0,1,0],1),2)  # must bypass band 1

    def test_compulsory_slot_fill_excludes_incoming_band_from_victims(self):
        from harpq.marian_retention_floor import minimum
        for seq in product(range(3),repeat=5):
            for cap in (1,2,3):
                self.assertEqual(minimum(seq,cap,bypass=False),exact(seq,cap,False))
        self.assertEqual(minimum([0,1,0],1,bypass=False),3)
        with self.assertRaises(ValueError):minimum([0],0,bypass=False)

    def test_pair_orders_tail_and_layer_isolation(self):
        from harpq.marian_retention_floor import floors
        a=bytes([0]*6+[1]*6+[0]*6);b=bytes([2]*6+[2]*6)
        for x,y in [(a,b),(b,a)]:
            def seq(k):return tuple(x[k::6]+y[k::6])
            def paired(k):
                u,v=x[k::6],y[k::6];out=[]
                for t in range(max(len(u),len(v))):
                    band=[z[t] for z in (u,v) if t<len(z)];out.extend(dict.fromkeys(band))
                return tuple(out)
            f=floors(x,y,"narrow")
            for k,tr in (("serial",seq),("paired",paired)):
                self.assertEqual(f[k],[sum(exact(tr(j),cap) for j in range(6))*n
                                      for cap,n in ((2,FRAME_PAIR),(1,CODE))])
