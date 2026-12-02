import unittest
from hashlib import sha256
import numpy as np
from harpq.v4_residual_cache import capacity, leaf_ids, fit_hot, replay, extent_runs
from harpq.channel_bands import LEAF


def position(shift=0):
    ranks=(np.arange(112)+shift)%112
    return np.tile(np.r_[ranks[:20],ranks[:60]].astype('u1'),(32,1))


class ResidualCacheTest(unittest.TestCase):
    def test_materialized_cache_preserves_prefix_after_bad_deeper_leaf(self):
        from harpq.v4_frame_store import FrameStore
        from harpq.v4_prefix import BOOK,HEAD,frame
        from harpq.integrity import crc32c
        root=b'x'*32;book=bytes.fromhex(BOOK);name='model.layers.0.mlp.down_proj'
        body=bytes(34*4096)
        one=frame(name,0,0,1,book,root,body);two=frame(name,0,0,2,book,sha256(one).digest(),body)
        # A digest by itself is not a valid codec frame. Bind that bad frame in the fixture.
        bad=two[:HEAD.size]+b'!'+two[HEAD.size+1:]
        rows=[one,bad];calls=[]
        def read(p,off,n,total):
            calls.append((off,n));q=off//LEAF-1
            return b''.join(rows[q:q+n//LEAF]),n
        hot=np.zeros(10752,bool);hot[[1,2]]=True
        store=FrameStore(hot,crc32c,read,(FileNotFoundError,))
        def request():
            pins=[root.hex(),'','',sha256(one).hexdigest(),sha256(rows[1]).hexdigest()]
            return store.fetch(None,0,0,'down',2,name,root,pins)
        a=request();self.assertEqual((len(a[0]),*a[1:]),(1,2*LEAF,0,'invalid'))
        rows[1]=two
        b=request();self.assertEqual((len(b[0]),*b[1:]),(2,LEAF,1,None))
        c=request();self.assertEqual((len(c[0]),*c[1:]),(2,0,2,None))
        self.assertEqual(calls,[(LEAF,2*LEAF),(2*LEAF,LEAF)])

    def test_identity_includes_ancestor_and_layer(self):
        ids=leaf_ids(position())
        self.assertEqual(len(np.unique(ids)),2944)
        self.assertEqual(ids[0,0],0)
        self.assertEqual(ids[0,20],1)
        self.assertEqual(ids[0,80],2)
        self.assertEqual(ids[1,0],336)
        bad=position();bad[0,1]=bad[0,0]
        with self.assertRaises(ValueError):leaf_ids(bad)

    def test_cold_fill_no_cross_request_credit_and_actual_donor_bill(self):
        x=position();a=np.stack([x,x,x])[None,...]
        c=capacity(2)
        self.assertLessEqual(c['slots']*LEAF+c['metadata'],c['donated'])
        self.assertGreater(c['disk'],c['slots']*LEAF)
        hot=fit_hot(a,2)
        for mode in ('fixed','last'):
            r=list(replay(a[0],2,mode,hot))
            self.assertEqual([t['hits'] for t in r],[0,c['slots'],c['slots']])
            self.assertEqual(r[1]['net_delta'],c['disk']-c['slots']*LEAF)
            self.assertEqual(next(replay(a[0],2,mode,hot))['hits'],0)

    def test_only_missing_sibling_is_read(self):
        ids=leaf_ids(position())
        for missed,expected in [([1,2],[(1,2)]),([2],[(2,1)]),([0,1],[(0,1),(1,1)])]:
            mask=np.isin(ids[0],missed)
            self.assertEqual(extent_runs(ids[0,mask],0),expected)
        with self.assertRaises(ValueError):extent_runs([336],0)
