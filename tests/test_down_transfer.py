import unittest
from harpq.down_transfer import quota,bill


class Transfer(unittest.TestCase):
    def test_deep_purchase_moves_only_down_refinements_and_preserves_all_predecessors(self):
        self.assertEqual(quota('deep',1),(20,60,44,0))
        self.assertEqual(quota('deep',24),(20,60,8,0))
        self.assertEqual(quota('wide',31),(20,56,12,0))
        for arm in ('base','deep','wide','recipient','donor'):
            for i in range(32):
                u,a,b,c=quota(arm,i);self.assertTrue(112>=a>=b>=c==0 and u==20)
        self.assertEqual(bill('base'),422051840)
        self.assertEqual(bill('wide'),bill('deep'));self.assertEqual(bill('base'),bill('deep'))
        self.assertEqual(bill('recipient')-bill('deep'),32*143360)
        self.assertEqual(bill('deep')-bill('donor'),32*143360)
        with self.assertRaises(ValueError):bill('bf16')
