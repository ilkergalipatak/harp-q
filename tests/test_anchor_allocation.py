import itertools
import unittest
import numpy as np

from harpq.anchor_allocation import allocate, stratified, permuted_control, load_table, table_bytes


class AnchorAllocation(unittest.TestCase):
    def test_physical_plan_is_one_byte_per_matrix_in_canonical_order(self):
        plan={'z':4,'b':2,'t':3}
        self.assertEqual(table_bytes(plan),bytes([2,3,4]))
        self.assertEqual(load_table(plan,table_bytes(plan)),plan)
        for bad in (b'',bytes([4,1,2]),bytes([2,3,4,3])):
            with self.assertRaises(ValueError):load_table(plan,bad)

    def test_exact_multiple_choice_agrees_with_full_search_and_not_greedy(self):
        rows={'a':([5,9,13],[1.,.7,.1]),'b':([3,6,9],[.9,.6,.59]),
              'c':([2,7,12],[1.2,.5,.3])}
        for cap in range(10,35):
            value,spent,depths=allocate(rows,cap)
            feasible=[]
            for ds in itertools.product(range(3),repeat=3):
                total=sum(r[0][i] for r,i in zip(rows.values(),ds))
                if total<=cap: feasible.append((sum(r[1][i] for r,i in zip(rows.values(),ds)),total))
            self.assertAlmostEqual(value,min(v for v,_ in feasible))
            self.assertEqual(spent,sum(rows[n][0][d-2] for n,d in depths.items()))
            self.assertEqual(allocate(dict(reversed(list(rows.items()))),cap),(value,spent,depths))
        with self.assertRaises(ValueError):allocate(rows,9)
        with self.assertRaises(ValueError):allocate({'x':([1,2,3],[1,float('nan'),0])},2)

    def test_heldout_windows_have_no_overlapping_text_or_coordinates(self):
        c=np.arange(12000,dtype='i8')
        starts,rows=stratified(c,12,[(0,555)],[],123)
        s2,r2=stratified(c,12,[(s,s+65) for s in starts],[rows],124)
        self.assertTrue(all(b+129<=a or a+129<=b for a in starts for b in s2))
        self.assertEqual(len(rows),12)
        np.testing.assert_array_equal(r2,np.stack([c[s:s+65] for s in s2]))
        with self.assertRaises(ValueError):stratified(np.zeros_like(c),12,[],[],123)

    def test_score_blind_permutation_preserves_each_operator_histogram(self):
        plan={f'model.layers.{i}.mlp.up_proj':2+(i%3) for i in range(32)}
        null=permuted_control(plan)
        self.assertEqual(sorted(plan.values()),sorted(null.values()))
        self.assertNotEqual(plan,null)
