import unittest
import numpy as np
from harpq.cold_up_groups import keep_for, spans, bill, quality_gate


class ColdUp(unittest.TestCase):
    def test_partial_parent_cannot_be_replaced_by_a_valid_sibling(self):
        from hashlib import sha256
        from harpq.cold_up_groups import parent_body,BODY,FRAME
        from harpq.v4_prefix import frame,BOOK
        from harpq.integrity import crc32c
        book=bytes.fromhex(BOOK);n='model.layers.0.mlp.up_proj'
        f=frame(n,0,0,0,book,book,bytes(BODY),crc32c)
        self.assertEqual(len(f),FRAME)
        self.assertEqual(parent_body(n,0,f,sha256(f).digest(),crc32c),bytes(BODY))
        for k,raw,pin in ((1,f,sha256(f).digest()),(0,f,bytes(32)),(0,f[:-1],sha256(f).digest())):
            with self.assertRaises(ValueError):parent_body(n,k,raw,pin,crc32c)

    def test_ties_keep_lowest_ids_and_preserve_all_paid_ancestors(self):
        g=np.ones((112,128),'f4'); g[-1,1]=2
        keep=keep_for(g,16)
        self.assertEqual(keep,list(range(95))+[111])
        self.assertEqual(spans(keep),[(0,95),(111,1)])
        with self.assertRaises(ValueError):spans([1,1])
        with self.assertRaises(ValueError):keep_for(g,90)

    def test_never_count_down_and_do_not_charge_hot_ram_as_storage(self):
        self.assertEqual(bill(16,4),dict(up_guest_saved=0,up_h2d_saved=32*16*36*4096,down_saved=0))
        self.assertEqual(bill(16,2)['up_guest_saved'],31*16*37*4096)

    def test_no_selected_arm_when_only_cheap_or_inconsistent_candidate_passes(self):
        b=np.ones((32,64));loss={s:b.copy() for s in (0,8,16,32,48)}
        self.assertEqual(quality_gate(loss)['choice'],48)
        for s in (16,32,48):loss[s][:16,16:]+=.04
        self.assertIsNone(quality_gate(loss)['choice'])
