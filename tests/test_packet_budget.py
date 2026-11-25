import unittest
from harpq.packet_budget import cache_limits


class PacketBudgetTests(unittest.TestCase):
    def test_old_presets_and_asymmetric_retention(self):
        m=1<<20
        self.assertEqual(cache_limits(None,None),('split',256*m,256*m))
        self.assertEqual(cache_limits('zero',None),('zero',0,0))
        self.assertEqual(cache_limits(None,[0,1280]),('custom',0,1280*m))
        self.assertEqual(cache_limits(None,[512,0]),('custom',512*m,0))

    def test_never_round_an_invalid_or_ambiguous_budget(self):
        for preset,pair in [('split',[128,64]),('unknown',None),(None,[1]),(None,[-1,0]),
                            (None,[0,4097]),(None,[True,0]),(None,[.5,2])]:
            with self.assertRaises(ValueError):cache_limits(preset,pair)
