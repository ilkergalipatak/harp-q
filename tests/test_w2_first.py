import unittest
from hashlib import sha256
import numpy as np
from harpq.w2_first import base,table,encode,decode,wrap,unwrap,size,TAGS

class W2First(unittest.TestCase):
    def test_role_hybrid_changes_exactly_32_of_96_matrices(self):
        from harpq.w2_first import role_arm
        from harpq.ffn_floor import NAMES
        for role in ('gate','up','down'):
            for src,dst in (('g4','s4'),('s4','g4')):
                got=[n for n in NAMES if role_arm(src+'-'+role,n)==dst]
                self.assertEqual(got,[f'model.layers.{j}.mlp.{role}_proj' for j in range(32)])
        with self.assertRaises(ValueError):role_arm('t4-up',NAMES[0])
    def test_reader_can_run_without_optional_tail_and_rechecks_admitted_bytes(self):
        import tempfile
        from pathlib import Path
        from harpq.b1_reader import Reader,cost
        from harpq.integrity import crc32c
        x=np.ones((128,128),'f4');pack=encode(x,'t',table(x,'t'));n='model.layers.0.mlp.up_proj'
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=bytes(32);h={};sz={}
            for tag,b in zip(TAGS['t'],pack,strict=True):
                f=wrap(n,0,128,tag,p,b);p=sha256(f).digest();h[tag]=p.hex();sz[tag]=len(f)
                if tag!='t1':(root/(n+'.'+tag)).write_bytes(f)
            m={'shape':[128,128],'sizes':sz,'sha':h}
            reader=Reader(root,{n:m},'t',crc32c,direct=False)
            try:
                out=np.empty(reader.max_payload,'u1')
                with self.assertRaises(ValueError):reader.load(n,4,out[:len(pack[0])])
                self.assertEqual(reader.load(n,4,out),(1,*cost(m,'t',1)))
                self.assertEqual(out[:len(pack[0])].tobytes(),pack[0])
                f=root/(n+'.g0');blob=f.read_bytes();f.write_bytes(blob[:-1]+bytes([blob[-1]^1]))
                with self.assertRaises(ValueError):reader.load(n,4,out)
            finally:reader.close()
    def test_placement_uses_framed_saved_bytes_without_exceeding_budgets(self):
        from harpq.b1_reader import placement
        v={'b':(30,10),'a':(20,10),'c':(10,5)}
        self.assertEqual(placement(v,10,11),{'b':('gpu',0,10),'a':('ram',0,10)})
        for costs,cap in [(v,-1),({'q':(0,2)},1),({'q':(1,0)},1)]:
            with self.assertRaises(ValueError):placement(costs,cap,0)
    def test_shards_map_weight_keys_to_logical_modules_not_bias_or_attention(self):
        from harpq.w2_first import source_names
        n='model.layers.0.mlp.up_proj'
        self.assertEqual(source_names([n,n+'.bias',n+'.weight','model.layers.0.self_attn.q_proj.weight']),[(n,n+'.weight')])
    def test_base_learns_assignments_and_exactly_reproduces_two_magnitudes(self):
        x=np.tile(np.array([-.25,1.75,.25,-1.75],dtype='f4'),4096).reshape(128,128)
        a,b,i=base(x.reshape(-1,128),'g')
        np.testing.assert_array_equal(a,.25);np.testing.assert_array_equal(b,1.75)
        self.assertEqual(i.sum(),x.size//2)
        p=encode(x,'t',table(x,'t'));np.testing.assert_array_equal(decode(p[:1],'t',128),x)
    def test_all_prefixes_are_finite_deterministic_and_last_stages_can_keep_parent(self):
        x=np.random.default_rng(79).normal(size=(128,256)).astype('f2').astype('f4');x[0]=0
        for model in ('s','g','t'):
            cb=table(x,model);p=encode(x,model,cb);self.assertEqual(p,encode(x,model,cb))
            errors=[]
            for j in range(1,len(p)+1):
                y=decode(p[:j],model,256);self.assertTrue(np.isfinite(y).all())
                errors.append(np.linalg.norm(x-y))
            self.assertLess(errors[1],errors[0]);self.assertEqual(errors[1:],sorted(errors[1:],reverse=True))
        self.assertEqual(encode(x,'t',table(x,'t'))[0],encode(x,'g',table(x,'g'))[0])
    def test_stage_requires_framed_parent_and_rejects_tamper(self):
        x=np.zeros((128,128),'f4');p=encode(x,'t',table(x,'t'));parent=bytes(32)
        for j,(tag,body) in enumerate(zip(TAGS['t'],p,strict=True)):
            f=wrap('n',0,128,tag,parent,body)
            self.assertEqual(len(f),size(128,tag));self.assertEqual(unwrap(f,'n',0,128,tag,parent),body)
            with self.assertRaises(ValueError):unwrap(f[:-1]+bytes([f[-1]^1]),'n',0,128,tag,parent)
            if j:
                with self.assertRaises(ValueError):unwrap(f,'n',0,128,tag,bytes(32))
            parent=sha256(f).digest()
