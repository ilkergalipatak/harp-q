import unittest
import numpy as np
from pathlib import Path
import sys
from harpq.anchor_block_signal import best_pair, depth_groups, single, pair_plan, apply_grouped
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_anchor_blocks import choose_by_rows, rank_corr, compare_gate
from harpq.anchor_confirmation import choose_panels, final_decision
from audit_anchor_confirmation import check_table


class BlockSignal(unittest.TestCase):
    def test_equal_size_permutation_is_not_the_frozen_runtime_policy(self):
        m={f'model.layers.{k}.{op}':{'shape':[128,128],'size':[8192,8192,8192,8192]}
           for k in range(32) for op in range(7)}
        exact=bytes(2 if n.startswith('model.layers.4.') else 4 if n.startswith('model.layers.1.')
                    else 3 for n in sorted(m))
        self.assertEqual(check_table(m,exact,4,1),check_table(m,bytes([3]*224),None,None))
        with self.assertRaises(ValueError):check_table(m,exact,1,4)

    def test_confirmation_excludes_old_coordinates_and_requires_both_external_gates(self):
        wiki=np.arange(45000);play=np.arange(60000,105000)
        starts,rows=choose_panels(wiki,play,[(190,400)],[(2000,2065)],[])
        for k,lo,hi in [('wiki',190,400),('play',2000,2065)]:
            self.assertTrue(all(s+129<=lo or s>=hi+64 for s in starts[k]))
            self.assertEqual(rows[k].shape,(64,65))
        b=np.arange(64,dtype='f8')/40+1
        def panel(q):return {'chosen':b-.02,'w6':b,'rotated':b,'q4':q}
        self.assertTrue(final_decision({'wiki':panel(b),'play':panel(b)})['advance'])
        failed=final_decision({'wiki':panel(b-.06),'play':panel(b)})
        self.assertFalse(failed['advance']);self.assertFalse(failed['wiki']['external'])

    def test_independent_pair_enumeration_gate_and_proxy_ranking(self):
        base=np.arange(32.)/20
        rows={'w6':base}
        for k in range(32):
            rows[f'b{k}-4']=base+(k+1)/100
            rows[f'b{k}-8']=base-(k+1)/100
        self.assertEqual(choose_by_rows(rows)[:2],(0,31))
        self.assertAlmostEqual(rank_corr([1,1,2],[4,4,3]),-1)
        a=np.arange(64.)/30
        self.assertTrue(compare_gate(a-.02,a,a-.01,-.02)['pass'])
        self.assertFalse(compare_gate(a-.02,a,a-.03,-.02)['pass'])
        self.assertFalse(compare_gate(a-.02,a,a-.01,.001)['pass'])

    def test_projection_preserves_world_sample_and_position_order(self):
        x=np.arange(4*3*2*5).reshape(12,2,5)
        plans=[single(7,d) if d!=3 else single() for d in (4,3,2,4)]
        # Each requested matrix has a different depth but only one copy is required per group.
        reads=[]
        def project(a,d):
            reads.append(d)
            return a[...,:2]*d
        y=apply_grouped(x,plans,7,project,np.concatenate)
        np.testing.assert_array_equal(y,np.concatenate([v[...,:2]*p[7] for v,p in zip(np.split(x,4),plans)]))
        self.assertEqual(sorted(reads),[2,3,4])
        with self.assertRaises(ValueError):apply_grouped(x[:11],plans,7,project,np.concatenate)

    def test_exact_pair_excludes_collisions_and_breaks_ties(self):
        base=np.arange(32.)/4
        down=np.tile(base,(32,1))+0.05; up=np.tile(base,(32,1))-0.02
        down[5]=base-.5; up[5]=base-.4; up[1]=base-.2; up[2]=base-.2
        d,r,p=best_pair(base,down,up)
        self.assertEqual((d,r),(5,1));self.assertAlmostEqual(p,-.7)
        with self.assertRaises(ValueError):best_pair(base,down[:31],up)

    def test_mixed_batch_indices_partition_each_window_without_mixing_policies(self):
        plans=[single(),single(8,2),single(4,4),single(8,4)]
        self.assertEqual(depth_groups(plans,8),{2:[1],3:[0,2],4:[3]})
        self.assertEqual(depth_groups(plans,4),{3:[0,1,3],4:[2]})
        self.assertEqual(pair_plan(2,9).count(3),30)
        self.assertEqual(pair_plan(2,9)[2:10:7],(2,4))
        with self.assertRaises(ValueError):pair_plan(2,2)
