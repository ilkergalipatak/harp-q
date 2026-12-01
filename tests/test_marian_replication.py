import unittest

from harpq.marian_replication import unseen, arm, checked_view, bill, PANEL


class NewSegments(unittest.TestCase):
    def test_charge_actual_extents_or_folded_residency(self):
        from harpq.marian_band_cache import receipt, FRAME_PAIR, CODE
        bands=bytes(6);r=dict(ids=[0],bands=bands.hex(),**receipt(bands,[(0,0,FRAME_PAIR,CODE)]*6))
        self.assertEqual(bill(r,False),[6*FRAME_PAIR,6*CODE])
        r['sources']='';self.assertRaises(ValueError,bill,r,False)
        s=dict(ids=[0],resident_calls=[1]*6)
        self.assertEqual(bill(s,True),[0,0]);s['file_h2d']=[0,0];self.assertRaises(ValueError,bill,s,True)

    def test_counterbalance_and_blindness(self):
        self.assertEqual([arm(i,False,3)[:3] for i in range(4)],
            [(True,False,True),(False,False,True),(False,True,True),(True,True,True)])
        clocks=[arm(i,True,3) for i in range(8)]
        self.assertEqual([x[:3] for x in clocks[:4]],[(True,False,False),(True,False,True),
                         (False,False,True),(False,False,False)])
        self.assertEqual([x[:3] for x in clocks[:4]],[x[:3] for x in clocks[4:][::-1]])
        self.assertEqual(clocks[-1][-1],[0,1,2,1,0])
        r=[dict(id=str(i),src=[i+1,0]) for i in range(256)]
        self.assertEqual(checked_view(dict(panel=PANEL,rows=r),False),r)
        r[42]['tgt']=[1,0]
        with self.assertRaises(ValueError):checked_view(dict(panel=PANEL,rows=r),False)

    def test_disjoint_token_sequences_stable_under_input_reordering(self):
        def row(i):return dict(id=str(i),doc=str(i%3),src=[i+1,0],tgt=[i+30,0])
        raw=[row(i) for i in range(17)]
        raw[3]['tgt']=raw[1]['tgt']
        raw[4]['src']=raw[0]['src']
        raw[7]['src']=raw[8]['src']
        authored=[{'src':raw[6]['src'],'tgt':raw[5]['tgt']}]
        new=unseen(raw,raw[:2],authored,6,3)
        self.assertEqual(new,unseen(raw[::-1],raw[:2],authored,6,3))
        self.assertEqual(len(set(r['doc'] for r in new[:3])),3)
        self.assertTrue({r['id'] for r in new}.isdisjoint({'0','1','3','4','5','6'}))
        for k in ('src','tgt'):self.assertEqual(len(set(tuple(r[k]) for r in new)),6)
        with self.assertRaises(ValueError):unseen(raw,raw[:2],authored,15,3)
