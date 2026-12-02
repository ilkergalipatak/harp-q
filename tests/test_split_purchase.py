import unittest
import numpy as np
from harpq.split_purchase import QUOTAS,select_masks,spans,choose
from harpq.channel_bands import LEAF


class SplitPurchaseTests(unittest.TestCase):
    def test_replay_accepts_only_unpurchased_tail_roundoff(self):
        from harpq.split_purchase import replay_rank
        order=list(range(448));adj=order.copy();adj[288:290]=reversed(adj[288:290])
        self.assertEqual(replay_rank(adj,order,96),2)
        with self.assertRaises(ValueError):replay_rank(adj,order,289)
        broken=adj.copy();broken[290]=broken[289]
        with self.assertRaises(ValueError):replay_rank(broken,order,96)

    def test_distinct_rankings_allow_a_down_only_group_and_do_not_skip_ancestors(self):
        up=np.arange(112,dtype='f8');down=-up
        for q in QUOTAS.values():
            a,d=select_masks(up,down,q);s=spans(a,d)
            self.assertEqual(sum(n for _,n in s),92*LEAF)
            self.assertEqual(sum(bool(x) for x in a),q[0])
            self.assertEqual([int((d>=j).sum()) for j in (1,2,3)],list(q[1:]))
            self.assertFalse(a[0]);self.assertTrue(d[0])
            self.assertIn((LEAF,int(d[0])*LEAF),s)
        with self.assertRaises(ValueError):select_masks(up,down,(30,10,50,2))

    def test_ties_use_low_physical_id_and_ineligible_fit_is_not_selected(self):
        a,d=select_masks(np.ones(112),np.ones(112),QUOTAS['stock'])
        self.assertEqual(np.flatnonzero(a).tolist(),list(range(30)))
        self.assertEqual(np.flatnonzero(d==3).tolist(),[0,1])
        gold=np.full(64,3.);bad=gold.copy();bad[:32]-=.2
        self.assertIsNone(choose(gold,{'a':bad}))
        self.assertEqual(choose(gold,{'b':gold-.02,'a':gold-.02}),'a')

    def test_wrong_down_chain_is_rejected_without_invalidating_valid_up(self):
        from hashlib import sha256
        from harpq.v4_prefix import frame,BOOK
        from harpq.split_purchase import open_role
        book=bytes.fromhex(BOOK);up=sha256(b'up').digest();dn=sha256(b'dn').digest();part=bytes(34*4096)
        fu=frame('U',128*7,0,1,book,up,part);fd=frame('D',0,7,1,book,dn,part)
        f2=frame('D',0,7,2,book,sha256(fd).digest(),part)
        pins=[dn.hex(),'unused',sha256(fu).hexdigest(),sha256(fd).hexdigest(),sha256(f2).hexdigest(),'unused']
        self.assertEqual(open_role(fu,pins,'U',7,'up',1,up),[part])
        self.assertEqual(open_role(fd+f2,pins,'D',7,'down',2,dn),[part,part])
        self.assertIsNone(open_role(f2+fd,pins,'D',7,'down',2,dn))
        self.assertIsNone(open_role(fd,pins,'D',7,'down',1,up))
        self.assertIsNone(open_role(fu+fd,pins,'U',7,'up',1,up))
