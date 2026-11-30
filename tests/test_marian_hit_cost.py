import unittest


class HitCostTests(unittest.TestCase):
    def test_partition_and_pairing_exclude_first_count_positions_only_once(self):
        from harpq.marian_hit_cost import summarize
        src=bytes([0]*6+[2]*6+[2,2,1,2,2,2]+[2,1,0,2,2,2])
        case=('doc',src,[[2,4,8],[6,8,10]],[[1,2,4],[2,4,5]])
        r=summarize([case])
        self.assertEqual([r[k]['calls'] for k in r],[1,1,1])
        self.assertEqual(r['gpu_only']['round_ratios'],[2,3])
        self.assertAlmostEqual(r['gpu_only']['wide_mean_ms'],4e-6)
        self.assertFalse(r['gpu_only']['descriptive_support'])
        empty=summarize([('doc',src[:12],[[9],[9]],[[1],[1]])])
        self.assertIsNone(empty['file']['round_ratios'])
        for bad in (src[:-1],bytes([3])+src[1:]):
            with self.assertRaises(ValueError):summarize([('doc',bad,case[2],case[3])])
