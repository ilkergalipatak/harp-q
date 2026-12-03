import unittest
from harpq.joint_anchor import bill


class JointAnchor(unittest.TestCase):
    def test_native_and_framed_cold_warm_ownership(self):
        tiers=('gpu','host','host','transient')
        native=bill(tiers,0,False);cold=bill(tiers,0,True);warm=bill(tiers,4,True)
        self.assertEqual(cold['common'],[2071461888-4*33030144,156])
        self.assertEqual(warm['common'],[597491712-33030144,43])
        self.assertEqual(warm['h2d'],[997982208-3*33030144,70])
        self.assertEqual(warm['ram'],[400490496-2*33030144,27])
        self.assertEqual(warm['gpu'],[1073479680-33030144,86])
        self.assertEqual(native['common'],[2071461888,160])
        self.assertEqual(warm['target_read'],4*31338496)
        for bad in (('bad',)*4, ('gpu',)*3):
            with self.assertRaises(ValueError):bill(bad,1,True)

    def test_matched_hits_skip_only_the_owned_tier(self):
        from harpq.joint_anchor import matched
        tiers=('gpu','gpu','host','transient')
        a=matched(tiers,0);b=matched(tiers,1)
        self.assertEqual(a['reads'],[4,14,16,26]);self.assertEqual(a['copies'],a['reads'])
        self.assertEqual(b['reads'],[26]);self.assertEqual(b['copies'],[16,26])
        self.assertEqual(b['common'],[597491712-33030144,43])
        self.assertEqual(b['h2d'],[997982208,73])

    def test_renewed_mapping_preserves_capacity_not_largest_live_extent(self):
        from harpq.joint_anchor import check_scratch
        for mode,staging in [('stock',0),('joint',524288),('matched',524288)]:
            r=dict(host_scratch=107520000,device_scratch=234881024,aligned_staging=staging)
            check_scratch(r,mode)
            with self.assertRaises(ValueError):check_scratch(dict(r,host_scratch=48168960),mode)
