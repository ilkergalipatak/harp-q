import copy
import unittest
from hashlib import sha256

from harpq.integrity import crc32c


class EncoderRecords(unittest.TestCase):
    def test_geometry_and_reject_changed_padding_digest_or_crc(self):
        from harpq.marian_encoder_stream import layout,inspect_record,check_record
        rows,n,aligned=layout({'b':(2,3),'a':(2,)})
        self.assertEqual((rows,n,aligned),([['a',[2],0,8],['b',[2,3],8,24]],32,4096))
        data=bytes(range(32))+bytes(4064)
        m=inspect_record(data,n,crc32c)
        self.assertEqual(m['sha'],sha256(data).hexdigest())
        check_record(data,n,m,crc32c)
        for k in ('sha','crc'):
            bad=copy.copy(m);bad[k]=0
            with self.assertRaises(ValueError):check_record(data,n,bad,crc32c)
        with self.assertRaises(ValueError):inspect_record(data[:-1]+b'x',n,crc32c)
        with self.assertRaises(ValueError):inspect_record(data[:-1],n,crc32c)
        with self.assertRaises(ValueError):layout({'weight':(-1,5)})

    def test_exact_marian_block_not_a_subset_of_ffn_weights(self):
        from harpq.marian_encoder_stream import layout,shapes
        s=shapes();self.assertEqual(len(s),16)
        self.assertEqual(s['fc1.weight'],(2048,512));self.assertEqual(s['self_attn.q_proj.bias'],(512,))
        _,n,aligned=layout(s);self.assertGreater(n,12<<20);self.assertLess(aligned-n,4096)

    def test_memory_gain_cannot_mask_a_changed_intermediate_state(self):
        from harpq.marian_encoder_stream import decision
        gate=48<<20
        a=[{'ids':[8,1],'layers':[[0,'a'],[1,'b']],'output':'b'}]
        self.assertTrue(decision(a,a,gate+10,10)['advance'])
        self.assertFalse(decision(a,a,gate+9,10)['advance'])
        b=copy.deepcopy(a);b[0]['layers'][0][1]='c'
        self.assertFalse(decision(a,b,gate+10,10)['advance'])
