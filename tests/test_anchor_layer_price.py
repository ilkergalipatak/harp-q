import unittest
from harpq.anchor_layer_price import select_layers


class LayerPrice(unittest.TestCase):
    def test_frozen_indices_and_foreign_formats(self):
        def row(k):return [0,'|u1',[4096,8064],k,[4096,14336]]
        table={f'blk.{i}.ffn_down.weight':row('Q4_K' if i%2==0 else 'Q6_K') for i in range(32)}
        self.assertEqual(select_layers(table)[0],(0,14,30))
        table['blk.0.ffn_down.weight'][2]=[4096,8065]
        self.assertEqual(select_layers(table)[0],(2,14,30))
        del table['blk.7.ffn_down.weight']
        with self.assertRaises(ValueError):select_layers(table)
