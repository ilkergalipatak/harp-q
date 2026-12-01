import unittest
from collections import Counter
import numpy as np


class QuarterPanel(unittest.TestCase):
    def test_uses_only_registered_first_sixteen_and_rejects_duplicates_anywhere(self):
        from harpq.mc1_quarter import prompts
        a=np.zeros((512,65),dtype=np.int64);a[:,0]=np.arange(512)
        b=a.copy();b[:,0]+=512
        out=prompts(a,b)
        self.assertEqual(set(out),{(k,r) for k in ('wiki','play') for r in (64,192,320,448)})
        self.assertEqual(out['play',192],[704]+[0]*15)
        b[7,:16]=a[448,:16]
        with self.assertRaises(ValueError):prompts(a,b)

    def test_each_policy_has_own_reference_and_both_caps_without_timing(self):
        from harpq.mc1_quarter import cases
        jobs=cases()
        self.assertEqual(len({t for t,*_ in jobs}),48)
        seen=set();caps=Counter()
        for tag,g,row,key,arm,role in jobs:
            k=(key,row,arm)
            if role=='oracle':
                self.assertEqual(g,4);self.assertNotIn(k,seen);seen.add(k)
            else:
                self.assertIn(k,seen);caps[k,g]+=1
        self.assertEqual(len(seen),16)
        self.assertTrue(all(caps[k,g]==1 for k in seen for g in (2,4)))

    def test_io_replay_uses_layer_major_prompt_and_does_not_reuse_across_decode(self):
        from harpq.mc1_quarter import expected_traffic
        pages=np.broadcast_to(np.arange(472),(17,32,472)).copy()
        pages[7,0,-1]=480  # miss on both sides of this one changed set
        bill=expected_traffic(pages,[[10**10,10**10]]*2)
        self.assertEqual((bill[0]['misses'],bill[0]['hits'],bill[0]['read_requests']),(34,478,35))
        self.assertEqual(bill[0]['file_h2d'],[10**10-478*472*4096]*2)
        self.assertEqual(bill[1],dict(misses=32,hits=0,read_requests=32,file_h2d=[10**10]*2))
        with self.assertRaises(ValueError):expected_traffic(pages,[[0,0]])

    def test_only_complete_cap_matched_pairs_may_enter_clock(self):
        from harpq.mc1_quarter import cases,eligible
        records={t:dict(bits=[key,str(row)+arm],passed=True) for t,g,row,key,arm,role in cases()}
        self.assertEqual(len(eligible(records)),16)
        records['g4-q064-fixed-retain-physical-wiki']['passed']=False
        self.assertNotIn([4,'wiki',64],eligible(records))
        self.assertIn([2,'wiki',64],eligible(records))
        records['g2-q064-dynamic-retain-physical-wiki']['bits']=['changed']
        self.assertNotIn([2,'wiki',64],eligible(records))
        del records['g4-q448-dynamic-retain-oracle-play']
        with self.assertRaises(ValueError):eligible(records)
