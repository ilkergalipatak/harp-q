import unittest
import numpy as np
from harpq.anchor_packets import encode_stripe,decode_stripe
from harpq.ffn_floor import terms,centroids,base_decode,select_rows,framed_bill

class Floor(unittest.TestCase):
    def test_group_diagonal_predictor_and_local_oracle_have_distinct_information(self):
        from harpq.ffn_floor import block_table,diagnostic_rows
        w=np.zeros((512,256),'f4');w[:128,:128]=1;w[128:256,128:]=2
        tab=block_table(w)
        self.assertEqual(tab.shape,(4,2));self.assertEqual(tab.dtype,np.float16)
        x=np.zeros(256,'f4');x[128:]=1
        err=np.zeros(512,'f4');err[400]=2
        self.assertEqual(diagnostic_rows(x,tab,None,'predict'),[1])
        self.assertEqual(diagnostic_rows(x,tab,err,'oracle25'),[3])
        self.assertEqual(diagnostic_rows(x,tab,err,'oracle75'),[0,1,3])
    def test_direct_suffix_authenticates_the_framed_parent_not_just_its_payload(self):
        from hashlib import sha256
        from harpq.ffn_floor import open_selected
        from harpq.anchor_packets import frame
        from harpq.integrity import crc32c
        p,l,*_=encode_stripe(np.zeros((128,128),'f4'));n='example'
        parent=frame(n,0,128,0,bytes(32),p)
        seal=[sha256(x).hexdigest() for x in (p,l)]
        good=frame(n,0,128,1,sha256(parent).digest(),l)
        self.assertEqual(open_selected(good,n,0,128,p,seal,crc32c),l)
        for bad in [frame(n,0,128,1,sha256(p).digest(),l),good[:-1]]:
            with self.assertRaises(ValueError):open_selected(bad,n,0,128,p,seal,crc32c)
    def test_target_seal_and_paired_suffix_statistics(self):
        from harpq.ffn_floor import recover,contrast
        ids=np.zeros((64,65),'i8');ids[:,-1]=2
        raw=dict(known=np.zeros((64,63),'f4'),lz=np.full((64,64),5.),
                 last=np.zeros((64,32000),'f4'),top=np.zeros((64,64),'u2'))
        raw['last'][:,2]=2.;loss=recover(raw,ids)
        self.assertEqual(loss[4,-1],3.);self.assertEqual(loss[4,-2],5.)
        change=np.zeros_like(loss);change[:,:16]=30;change[:,16:]=.1
        stats=contrast(loss+change,loss)
        self.assertAlmostEqual(stats['mean_nll'],.1);self.assertAlmostEqual(stats['upper95_nll'],.1)
        with self.assertRaises(ValueError):recover(raw,ids[:,:64])
    def test_scale_weighted_centroids_minimize_fixed_code_error(self):
        gen=np.random.default_rng(8)
        x=gen.normal(size=(128,128)).astype('f4')*np.linspace(.002,3.,128,dtype='f4')[:,None]
        p=encode_stripe(x);target=decode_stripe(p[:2],128)
        c=centroids(terms(*p[:2],128))
        w=base_decode(p[0],128,c)
        ordinary=decode_stripe(p[:1],128)
        self.assertTrue(np.array_equal(base_decode(p[0],128,[1,5]),ordinary))
        self.assertLess(np.linalg.norm(w-target),np.linalg.norm(ordinary-target))
        for i in (0,1):
            for z in (-.1,.1):
                d=c.copy();d[i]+=z
                self.assertLess(np.linalg.norm(w-target),np.linalg.norm(base_decode(p[0],128,d)-target))
        zero=encode_stripe(np.zeros_like(x))
        self.assertEqual(centroids(terms(*zero[:2],128)),[1.,5.])
    def test_rank_depends_only_on_the_current_base_with_stable_ties(self):
        v=np.zeros(1024,'f4');v[512]=9;v[256]=3;v[128]=3
        self.assertEqual(select_rows(v,'energy',0),[1,4])
        self.assertEqual(select_rows(v,'static',3),[3,7])
        self.assertEqual(select_rows(v,'none',0),[])
        self.assertEqual(framed_bill(128,4096,[3,1],14336),2*135168)
        for bad in ([0,0],[112],[-1]):
            with self.assertRaises(ValueError):framed_bill(128,4096,bad,14336)
