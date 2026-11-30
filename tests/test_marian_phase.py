import unittest


class PhaseTests(unittest.TestCase):
    def test_region_target_requires_stability_and_explicit_clock_perturbation_guard(self):
        from harpq.marian_phase import target
        phases=[[20,10,60,5,5],[15,10,65,5,5]]
        self.assertEqual(target(phases,[200,200],[210,205]),('codes',True))
        self.assertEqual(target(phases,[200,200],[100,205]),('codes',False))
        self.assertEqual(target(phases,[1000,200],[1000,205]),('codes',False))
        self.assertEqual(target([phases[0],[60,10,20,5,5]],[200,200],[190,190]),(None,False))
        self.assertEqual(target([[35,35,10,10,10]]*2,[200,200],[190,190]),(None,False))

    def test_four_separate_views_and_warmups(self):
        from harpq.marian_phase import phase_view
        rows=list(range(256))
        for i in range(4):
            warm,data,fenced=phase_view(rows,i)
            self.assertEqual(warm,[0,1])
            indices=list(range(8,256,16))
            self.assertEqual(data,indices[::-1] if i>=2 else indices)
            self.assertEqual(fenced,i in (1,2))
        with self.assertRaises(ValueError):phase_view(rows[:255],0)

    def test_hook_contract_partitions_fc2_time_and_rejects_wrong_tier(self):
        from harpq.marian_phase import account
        # Five adjacent regions, then three nested host durations (read, stage, upload).
        def sample(start,source):
            return [start,start+3,start+4,start+12,start+15,start+18,
                    *([2,1,2] if source==0 else [0,0,2] if source==1 else [0,0,0])]
        tiers=[2,1,0,2,1,0];rows=[sample(i*20+3,s) for i,s in enumerate(tiers)]
        self.assertEqual(account([1,125],tiers,rows),([18,6,48,18,18],[4,2,8]))
        with self.assertRaises(ValueError):account([1,110],tiers,rows)
        with self.assertRaises(ValueError):account([1,125],tiers[::-1],rows)
        rows[2][6]=1000
        with self.assertRaises(ValueError):account([1,125],tiers,rows)
