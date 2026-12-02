import unittest
from harpq.w2_trellis import uses_trellis


class RoleCrossover(unittest.TestCase):
    def test_an_entire_projection_uses_one_parent_and_its_own_children(self):
        for arm,want in [('v4-v4',(False,False)),('tc-v4',(True,False)),('v4-tc',(False,True)),('tc-tc',(True,True))]:
            self.assertEqual(tuple(uses_trellis(arm,'model.layers.31.mlp.'+n+'_proj') for n in ('up','down')),want)
            self.assertFalse(uses_trellis(arm,'model.layers.0.mlp.gate_proj'))
        with self.assertRaises(ValueError):uses_trellis('oops','model.layers.0.mlp.up_proj')
