import unittest
import numpy as np
from harpq.down_fallback import geometry,moments,fit_table,error,fields,reconstruct,wire,unwire
from harpq.mistral_cells import encode,decode

class MissingTail(unittest.TestCase):
    def test_known_table_from_weighted_group_scales(self):
        ids=np.tile(np.arange(8,dtype='u1'),(2,16))
        s=np.array([[.5],[2.]])
        truth=np.maximum(0,np.arange(8)-.1);truth[0]=.25
        m=moments(ids,s,s*truth[ids],8)
        t=fit_table(m,2)
        np.testing.assert_array_equal(t,truth.astype('<f2'))
        self.assertLess(error(m,t),error(m,geometry(2)[0])*.001)
        with self.assertRaises(ValueError):fit_table(m*0,2)

    def test_parent_only_identity_and_signed_zero_reconstruction(self):
        rng=np.random.default_rng(21);w=rng.normal(size=(128,256)).astype('f4')
        w[0,:3]=[-.00005,.00005,0.]
        p=encode(w)
        for d in (2,3):
            s,neg,k=fields(p[:d],256)
            v=geometry(d)[0]
            np.testing.assert_array_equal(reconstruct(s,neg,k,v),decode(p[:d],256))
            v=v.copy();v[0]=.04
            y=reconstruct(s,neg,k,v)
            self.assertLess(y[0,0],0);self.assertGreater(y[0,1],0)
        with self.assertRaises(ValueError):fields(p,256)

    def test_wire_rejects_corrupt_padding_and_bad_cell(self):
        tabs={d:geometry(d)[0] for d in (2,3)}
        raw=wire(tabs);self.assertEqual(len(raw),4096)
        for d in tabs:np.testing.assert_array_equal(unwire(raw)[d],tabs[d])
        for bad in [raw[:-1],raw[:-1]+b'x',b'\x00\x7c'+raw[2:]]:
            with self.assertRaises(ValueError):unwire(bad)

    def test_gate_needs_both_depths_and_each_odd_layer(self):
        from harpq.down_fallback import gate
        layers={i:dict(depth=3 if i in (1,24,29,30) else 2,old=1.,
                       new=.9 if i%2 else None) for i in range(32)}
        self.assertTrue(gate(layers)[0])
        layers[1]['new']=1.
        self.assertFalse(gate(layers)[0])
        with self.assertRaises(ValueError):gate({i:v for i,v in layers.items() if i!=21})

    def test_physical_auditor_can_be_loaded_on_cpu_without_torch(self):
        import subprocess,sys
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        subprocess.run([sys.executable,'-c',
            "import sys;sys.path[:0]=['src','scripts'];sys.modules['torch']=None;from qualify_down_fallback import audit"],
            cwd=root,check=True)
