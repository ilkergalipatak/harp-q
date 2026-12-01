from copy import deepcopy
import unittest


class CellReceipts(unittest.TestCase):
    def test_cannot_promote_by_changing_fixed_rows_or_dynamic_quota(self):
        from harpq.mistral_cell_receipts import compare
        b=[dict(arm=a,calls=224,dense_file_bytes=5396496384,selections={str(i):
            dict(hash='a'*64,pages=1933312,ranges=4096) for i in range(32)}) for a in ('staticmicro','micro')]
        old=dict(windows={v['arm']:[3.]*64 for v in b},batches=b);ref=deepcopy(old);new=deepcopy(ref)
        new['windows']={v['arm']:[2.99]*64 for v in b}
        new['batches'][1]['selections']['9']['hash']='b'*64
        self.assertEqual(compare(old,ref,new)['changed_dynamic_layer_hashes'],[9])
        new['batches'][0]['selections']['9']['hash']='b'*64
        with self.assertRaises(ValueError):compare(old,ref,new)
        new['batches'][0]=deepcopy(b[0]);new['batches'][1]['selections']['9']['pages']-=1
        with self.assertRaises(ValueError):compare(old,ref,new)
        new=deepcopy(ref);ref['windows']['micro'][1]+=.001
        with self.assertRaises(ValueError):compare(old,ref,new)
