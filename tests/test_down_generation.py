import unittest

from harpq.down_generation import checked_down, dispatch_name, verify_calls


class DownWire(unittest.TestCase):
    def test_transfer_floor_counts_compact_bytes_once_and_only_weight_slots(self):
        from harpq.down_generation import transfer_floor
        history=[['a',2,128,90],['b',3,128,50]]
        self.assertEqual(transfer_floor(history,10,2,35,120),
                         dict(unique_demand=152,weight_slots=35,floor=117,
                              actual=120,placement_headroom=3))
        for changed,pages,row,slots,actual in ((history*2,10,2,35,120),
                (history,10,2,35,116),(history,10,2,35,153),(history,-1,2,35,120)):
            with self.assertRaises(ValueError):transfer_floor(changed,pages,row,slots,actual)

    def test_midpoint_pair_never_reads_the_suffix_or_reuses_the_probe(self):
        import numpy as np
        from harpq.down_generation import midpoint
        a,b=(np.full((512,65),i,'i8') for i in (10,20))
        a[256,:16]=30;b[256,:16]=40
        expected={'wiki':[30]*16,'play':[40]*16}
        self.assertEqual(midpoint(a,b),expected)
        a[256,16:]=50
        self.assertEqual(midpoint(a,b),expected)
        b[256,:16]=a[0,:16]
        with self.assertRaises(ValueError):midpoint(a,b)

    def test_live_rows_never_rewrite_prefill_from_later_full_history(self):
        from harpq.down_generation import issued_rows
        self.assertEqual(issued_rows(0,16),slice(0,16))
        for step in (1,2,3):
            self.assertEqual(issued_rows(step,16+step),slice(15+step,16+step))
        for a,b in ((4,20),(1,16),(-1,15)):
            with self.assertRaises(ValueError):issued_rows(a,b)

    def test_forecast_uses_identical_registered_rows_in_all_arms(self):
        import numpy as np
        from harpq.down_generation import cohort_forecast
        from harpq.physical_cohort import draw
        old=np.ones(512);new=old.copy()
        new[draw('wiki')]-=.01
        r=cohort_forecast('wiki',old,new,old)
        self.assertAlmostEqual(r['candidate']['dense_upper_nll'],-.01)
        self.assertEqual(r['original']['dense_upper_nll'],0)
        with self.assertRaises(ValueError):cohort_forecast('wiki',old,new[:-1],old)

    def setUp(self):
        self.names=[f'model.layers.{i}.mlp.down_proj' for i in range(32)]
        self.old={n:dict(shape=[4096,14336],size=[1,2,3,4],sha=['0'*64]*4) for n in self.names}
        self.new={n:dict(m,sha=['1'*64]*4) for n,m in self.old.items()}

    def test_only_down_changes_without_changing_geometry_or_budget(self):
        self.assertEqual(checked_down(self.old,self.new),self.new)
        self.assertEqual(dispatch_name(self.names[31]),'MC1-'+self.names[31])
        self.assertEqual(dispatch_name('model.layers.1.mlp.up_proj'),'model.layers.1.mlp.up_proj')
        for change in (dict(shape=[14336,4096]),dict(size=[1,2,4,3])):
            with self.assertRaises(ValueError):
                checked_down(self.old,{**self.new,self.names[2]:dict(self.new[self.names[2]],**change)})
        with self.assertRaises(ValueError):
            checked_down(self.old,dict(list(self.new.items())[:-1]))

    def test_every_forward_proves_32_ordered_down_depths(self):
        calls=[[i,4 if i in (1,24,29,30) else 3] for i in range(32)]
        self.assertEqual(verify_calls(calls*4,4),128)
        for bad in (calls[:-1],calls[::-1],[[0,2]]+calls[1:]):
            with self.assertRaises(ValueError):
                verify_calls(bad,1)
