import unittest
from harpq.static_lane_twin import static_twin, fixed_groups


class StaticLaneTwinTest(unittest.TestCase):
    def test_role_hashes_are_selected_without_requantization(self):
        native = [[f"{2*i+r:064x}" for r in range(2)] for i in range(32)]
        mid = [[f"{64+2*i+r:064x}" for r in range(2)] for i in range(32)]
        claimed = [native[i] if not i%2 else mid[i] for i in range(32)]
        self.assertEqual(static_twin(native, mid, claimed), 64)
        claimed[13] = native[13]
        with self.assertRaises(ValueError):
            static_twin(native, mid, claimed)

    def test_static_cache_charges_only_whole_groups_at_same_budget(self):
        groups = list(fixed_groups())
        self.assertEqual(len(groups), 448)
        self.assertEqual(sum(n for _,_,n,_ in groups), 1806<<20)
        self.assertEqual(sum(n for _,_,n,hit in groups if hit), 210<<20)
        self.assertEqual(sum(n for _,_,n,hit in groups if not hit), 1596<<20)
        self.assertEqual(sum(not hit for _,_,_,hit in groups), 398)
