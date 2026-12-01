import itertools
import unittest
import numpy as np


class PartialSlotTest(unittest.TestCase):
    def test_clean_gaps_pay_a_minimum_for_a_fixed_copy_limit(self):
        from harpq.mc1_partial_slot import cover
        for dirty in itertools.combinations(range(8),5):
            for cap in (1,2,4):
                spans=cover(dirty,cap)
                candidates=[]
                for cuts in itertools.combinations(range(1,len(dirty)),cap-1):
                    edges=(0,*cuts,len(dirty))
                    candidates.append(sum(dirty[y-1]-dirty[x]+1 for x,y in zip(edges,edges[1:])))
                self.assertEqual(sum(y-x for x,y in spans),min(candidates))
                self.assertTrue(set(dirty)<={i for x,y in spans for i in range(x,y)})
                self.assertLessEqual(len(spans),cap)
        self.assertEqual(cover([],4),[])

    def test_resident_bands_stay_put_and_misses_reconstruct_exact_selection(self):
        from harpq.mc1_partial_slot import transition
        prior=tuple(range(59))
        want=[81,80]+list(range(1,58))[::-1]
        new,reads,dirty=transition(prior,want)
        self.assertEqual((reads,dirty),([80,81],[0,58]))
        self.assertEqual(set(new),set(want))
        self.assertEqual(new[1:58],prior[1:58])
        self.assertEqual(transition(new,want)[1:],([],[]))
        self.assertEqual(transition(None,want)[1],sorted(want))
        with self.assertRaises(ValueError):transition(prior,[0]*59)

    def test_only_prefill_can_reuse_a_partial_bundle_and_never_across_layers(self):
        from harpq.mc1_partial_slot import screen
        from harpq.qlayer import micro_pages
        a=np.broadcast_to(np.arange(59),(17,32,59)).copy();a[1:,0,0]=100
        v=screen(micro_pages(a))
        self.assertEqual(v['phases'][0]['read_bands'],32*59+1)
        self.assertEqual(v['phases'][0]['source_extents'],33)
        self.assertEqual(v['phases'][1]['read_bands'],32*59)
        self.assertEqual(v['unique_bands'],32*59+1)
        self.assertEqual(v['phases'][0]['legacy_bands'],33*59)
        self.assertEqual(v['phases'][0]['h2d_bands_4'],32*59+1)
