import itertools
import unittest

import numpy as np

from harpq.packet_quality import allocate, novel_positions


class PacketQuality(unittest.TestCase):
    def test_full_dependency_cost_and_joint_loss_match_brute_force(self):
        rng=np.random.default_rng(41)
        losses=rng.integers(0,8,size=(3,4,4)).astype(float)
        costs=[(8192,4096),(4096,4096),(4096,8192)]
        pairs=list(itertools.product(range(1,5),repeat=2))
        for cap in (8*4096,16*4096,30*4096):
            got=allocate(losses,costs,cap)
            valid=[]
            for ps in itertools.product(pairs,repeat=3):
                cost=sum(l*a+r*b for (l,r),(a,b) in zip(ps,costs))
                if cost<=cap:
                    valid.append((sum(row[l-1,r-1] for row,(l,r) in zip(losses,ps)),cost,ps))
            self.assertEqual(got,min(valid))
        with self.assertRaises(ValueError):allocate(losses,costs,7*4096)
        with self.assertRaises(ValueError):allocate(losses,[(8191,4096),*costs[1:]],30*4096)

    def test_shared_causal_prefix_or_duplicate_activation_is_not_held_out(self):
        a=np.arange(8,dtype='<f4').reshape(4,2)
        b=a+1;b[3]=a[2]
        self.assertEqual(novel_positions([1,9,6,7],a,[1,9,5,7],b),[2])
