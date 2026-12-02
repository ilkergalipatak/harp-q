import unittest
import numpy as np
from harpq.block_patch import fit_patch, frame, unframe, PAGE


class PatchTests(unittest.TestCase):
    def test_affine_intercept_and_generalization(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,8))
        e=x@rng.normal(size=(8,2))@rng.normal(size=(2,8))+3
        a,b,c=fit_patch(x[:80],e[:80],2)
        for t in (a,b,c): self.assertEqual(t.dtype,np.float16)
        pred=x[80:]@a@b+c
        self.assertLess(np.linalg.norm(e[80:]-pred),.1*np.linalg.norm(e[80:]))
        for t,s in zip((a,b,c),fit_patch(x[:80],e[:80],2)):np.testing.assert_array_equal(t,s)
        with self.assertRaises(ValueError):fit_patch(x,e,40)

    def test_exact_fixed_extent_and_identity(self):
        p='17'*32;shapes=((4096,16),(16,4096),(4096,))
        arrays=[np.full(s,j+1,'<f2') for j,s in enumerate(shapes)]
        raw=frame(21,p,*arrays);self.assertEqual(len(raw),PAGE)
        for x,y in zip(unframe(raw,21,p),arrays):np.testing.assert_array_equal(x,y)
        for v,i in [(raw[:-1],21),(raw[:-1]+b'\x01',21),(raw,20)]:
            with self.assertRaises(ValueError):unframe(v,i,p)

    def test_pooled_and_breadth_gates_both_required(self):
        from harpq.block_patch import verdict
        rows={str(i):{k:[1.]*8 for k in ('incumbent','donor','bias','patch')} for i in (0,10,21,31)}
        rows['31']['patch']=[.4]*8
        self.assertFalse(verdict(rows)['advance'])
        for i in ('0','10'):rows[i]['patch']=[.99]*8
        self.assertTrue(verdict(rows)['advance'])
        rows['0']['patch']=[-1.]*8
        with self.assertRaises(ValueError):verdict(rows)

    def test_layer_choice_requires_local_magnitude_and_row_breadth(self):
        from harpq.block_patch import patch_layers
        rows={str(i):dict(incumbent=[1.]*8,patch=[1.]*8) for i in range(32)}
        rows['4']['patch']=[.5]*6+[1.1]*2
        rows['5']['patch']=[.01]*5+[1.1]*3
        rows['6']['patch']=[.99]*7+[5.]
        self.assertEqual(patch_layers(rows),[4])
        with self.assertRaises(ValueError):patch_layers({'4':rows['4']})
