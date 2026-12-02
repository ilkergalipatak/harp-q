import unittest
import numpy as np
from harpq.w4_activation import distinct_windows,feedback

class ActivationFit(unittest.TestCase):
    def test_wide8_reads_diag_child_for_up_and_original_chain_for_down(self):
        from harpq.w4_activation import wide8_stages
        n='model.layers.0.mlp.up_proj';d=n.replace('up_', 'down_')
        m={'sizes':dict(g0=4096,t1=8192,t2=4096,t3=4096),'sha':dict(g0='b',t1='c',t2='d',t3='e')}
        h={'sha':{'diag':'q'}}
        self.assertEqual(list(wide8_stages(n,{}, {n:m},{n:h})),[('bank','g0',4096,'b'),('diag','t1',8192,'q')])
        self.assertEqual([z[:2] for z in wide8_stages(d,{}, {d:m},{})],[('bank',s) for s in ('g0','t1','t2','t3')])

    def test_byte_floors_allow_fractional_placement_but_do_not_count_host_hits_as_gpu_hits(self):
        from harpq.w4_activation import compact_floors
        self.assertEqual(compact_floors(105,40,30),(65,35))
        self.assertEqual(compact_floors(105,40,80),(65,0))
        self.assertEqual(compact_floors(105,120,0),(0,0))
        with self.assertRaises(ValueError):compact_floors(105,-1,30)

    def test_progressive_donors_never_modify_attention_and_switch_exact_roles(self):
        from harpq.w4_activation import tier_mode
        from harpq.ffn_floor import NAMES
        self.assertEqual([tier_mode('alt6',n) for n in NAMES[:6]],['g2','diag','t6','diag','g2','t6'])
        self.assertEqual([tier_mode('both8',n) for n in NAMES[:3]],['g2','g2','t8'])
        with self.assertRaises(ValueError):tier_mode('wide6','model.layers.4.self_attn.k_proj')
    def test_replacement_changes_only_the_w4_digest_and_excludes_stale_children(self):
        from harpq.w4_activation import replacement
        old={'n':{'shape':[128,128],'sizes':{'g0':8192,'t1':8192,'t2':8192,'t3':8192},
                  'sha':{'g0':'a'*64,'t1':'b'*64,'t2':'c'*64,'t3':'d'*64}}}
        v={'n':{'shape':[128,128],'size':8192,'sha':{'g0':'a'*64,'t1':'b'*64,'block':'f'*64}}}
        m=replacement(old,v,'block')['n'];self.assertEqual(m['sha'],{'g0':'a'*64,'t1':'f'*64});self.assertEqual(m['limit'],2)
        v['n']['sha']['g0']='0'*64
        with self.assertRaises(ValueError):replacement(old,v,'block')

    def test_direct_reader_stops_at_declared_limit_even_if_stale_upper_file_exists(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from hashlib import sha256
        from harpq.b1_reader import Reader,cost
        from harpq.w2_first import encode,table,wrap
        from harpq.integrity import crc32c
        x=np.ones((128,128),'f4');p=encode(x,'t',table(x,'t'));n='n';parent=bytes(32)
        with TemporaryDirectory() as d:
            root=Path(d);m={'limit':2,'shape':[128,128],'sizes':{},'sha':{}}
            for k,body in zip(('g0','t1'),p[:2]):
                data=wrap(n,0,128,k,parent,body);parent=sha256(data).digest()
                (root/(n+'.'+k)).write_bytes(data);m['sizes'][k]=len(data);m['sha'][k]=parent.hex()
            (root/(n+'.t2')).write_bytes(b'unrelated old refinement')
            reader=Reader(root,{n:m},'t',crc32c,direct=False)
            try:self.assertEqual(reader.load(n,4,np.empty(reader.max_payload,'u1')),(2,*cost(m,'t',2)))
            finally:reader.close()
    def test_split_rejects_shared_interior_ngram_not_just_duplicate_rows(self):
        a=np.arange(128,dtype='i8').reshape(2,64);b=a+300
        distinct_windows(a,b)
        b[1,7:23]=a[0,10:26]
        with self.assertRaises(ValueError):distinct_windows(a,b)

    def test_feedback_on_correlated_pair_beats_independent_rounding(self):
        # The true outputs depend mostly on the sum of the first two components.
        h=np.eye(128);h[0,1]=h[1,0]=.95
        w=np.zeros(128);w[:2]=.48
        grid=np.tile([0.,1.,2.,3.],(128,1))
        k=feedback(w,grid,h,np.zeros(128,bool))
        self.assertEqual(k[:2].tolist(),[0,1])
        fixed=np.zeros(128,bool);fixed[0]=True
        self.assertEqual(feedback(w,grid,h,fixed)[1],0)
