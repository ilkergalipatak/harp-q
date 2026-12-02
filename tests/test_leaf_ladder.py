import unittest
import numpy as np
from harpq.leaf_ladder import counts, extent_lengths, leaf_span


class LadderTests(unittest.TestCase):
    def test_partial_read_never_reaches_unpurchased_next_leaf(self):
        from harpq.channel_bands import LEAF
        self.assertEqual(leaf_span(111,2),(111*4*LEAF,2*LEAF,112*4*LEAF))
        for args in [(112,3),(0,1),(-1,4),(0,5)]:
            with self.assertRaises(ValueError):leaf_span(*args)
    def test_equal_budget_and_prefix_dependencies(self):
        ranked=np.arange(111,-1,-1)
        for name,expected in [('w6-23',(23,23,23,23)),('wide30',(30,30,30,2)),('shallow46',(46,46,0,0))]:
            z=extent_lengths(name,ranked)
            self.assertEqual(counts(name),expected)
            self.assertEqual(tuple(int((z>=i).sum()) for i in range(1,5)),expected)
            self.assertEqual(int(z.sum()),92)
            self.assertEqual(z[111],max(z))
        with self.assertRaises(ValueError):extent_lengths('wide30',np.zeros(112,int))
