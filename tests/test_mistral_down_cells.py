import unittest


class DownCells(unittest.TestCase):
    def test_external_gate_needs_both_comparators_and_resamples_intact_strata(self):
        import numpy as np
        from harpq.mistral_cell_receipts import down_external
        q=np.full(512,3.);old=q+.02;new=q+.001
        self.assertTrue(down_external(new,old,q)['advance'])
        self.assertFalse(down_external(q+.015,old,q)['advance'])
        self.assertFalse(down_external(q,q,q)['advance'])
        shifts=np.repeat(np.r_[np.zeros(16),np.full(16,.04)],16)
        a=down_external(q+shifts,old,q)['q4']
        self.assertEqual(a['strata_wins'],0)
        self.assertGreater(a['upper_nll'],a['delta_nll'])
        with self.assertRaises(ValueError):down_external(q[:-1],old,q)

    def test_down_inventory_is_exclusive_and_transposed_not_reshaped(self):
        from harpq.mistral_cell_pack import projection_scope
        down,shape=projection_scope('down');up,legacy=projection_scope('up')
        self.assertEqual(shape,[4096,14336]);self.assertEqual(legacy,[14336,4096])
        self.assertEqual(down,{f'model.layers.{i}.mlp.down_proj' for i in range(32)})
        self.assertTrue(down.isdisjoint(up))
        with self.assertRaises(ValueError):projection_scope('both')

    def test_receipt_rejects_wrong_layer_even_if_number_of_w8_layers_is_right(self):
        from harpq.mistral_cell_pack import down_levels
        depths={f'model.layers.{i}.mlp.down_proj':(4 if i in (1,24,29,30) else 3) for i in range(32)}
        self.assertEqual(down_levels(depths).count(4),4)
        depths['model.layers.0.mlp.down_proj']=4;depths['model.layers.1.mlp.down_proj']=3
        with self.assertRaises(ValueError):down_levels(depths)
