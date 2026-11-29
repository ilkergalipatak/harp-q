import unittest
import numpy as np
from harpq.k_tail import select_tails


class KTailTest(unittest.TestCase):
    def test_restricted_view_has_no_omitted_tail_and_keeps_shared_full(self):
        from harpq.k_tail import visible_files
        meta={'index':{'blk.0.attn_v.weight':{'kind':'Q6_K'},'blk.1.attn_q.weight':{'kind':'Q4_K'},
                       'output.weight':{'kind':'Q6_K'}},'norms':{'output_norm.weight':'hash'}}
        allowed=visible_files(meta,['blk.0.attn_v.weight'])
        self.assertNotIn('blk.0.attn_v.weight.2',allowed)
        self.assertIn('blk.0.attn_v.weight.1',allowed);self.assertIn('output.weight.2',allowed)
        self.assertIn('manifest.json',allowed);self.assertIn('output_norm.weight',allowed)
        for invalid in (['output.weight'],['blk.1.attn_q.weight'],['missing'],['blk.0.attn_v.weight']*2):
            with self.assertRaises(ValueError):visible_files(meta,invalid)

    def test_each_comparator_and_bound_matters(self):
        from harpq.k_tail import panel_passes
        self.assertTrue(panel_passes(.005,.006,-.001))
        self.assertFalse(panel_passes(.011,-.1,-.01))
        self.assertFalse(panel_passes(-.1,.011,-.01))
        self.assertFalse(panel_passes(-.1,-.1,0))
        with self.assertRaises(ValueError):panel_passes(float('nan'),0,0)

    def test_role_budget_and_numeric_tiebreak(self):
        names=[f'blk.{i}.{r}.weight' for r in ('attn_v','ffn_down') for i in range(16)]
        base=np.arange(32)*.01+3
        rows={n:base+(0 if 'attn_v' in n else -int(n.split('.')[1])) for n in reversed(names)}
        chosen,control,cost=select_tails(base,rows)
        self.assertEqual(set(chosen),{f'blk.{i}.attn_v.weight' for i in range(8)}|
                         {f'blk.{i}.ffn_down.weight' for i in range(8,16)})
        self.assertEqual(set(control),set(names)-set(chosen))
        self.assertAlmostEqual(cost,-sum(range(8,16)))
        with self.assertRaises(ValueError):select_tails(base,dict(rows, **{names[0]:np.ones(31)}))
        with self.assertRaises(ValueError):select_tails(base,{k:v for k,v in rows.items() if k!=names[0]})
