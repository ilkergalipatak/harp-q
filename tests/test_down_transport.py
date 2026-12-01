import random
import unittest


class DownTransport(unittest.TestCase):
    def test_block_records_charge_both_modes_and_short_tail(self):
        from harpq.down_transport import BLOCK,measure_stage
        noise=random.Random(816).randbytes(BLOCK)
        raw=noise+bytes(BLOCK)+b'x'
        got=measure_stage(raw)
        import zlib
        expect=BLOCK+len(zlib.compress(bytes(BLOCK),1))+1+12
        self.assertEqual((got['wire'],got['raw_blocks'],got['blocks'],got['plain']),
                         (expect,2,3,len(raw)))
        self.assertEqual(measure_stage(memoryview(raw)),got)
        with self.assertRaises(ValueError):measure_stage(b'')

    def test_headroom_counts_only_nonresident_down_bytes(self):
        from harpq.down_transport import counterfactual
        rows={'a':[dict(plain=100,wire=50)],'b':[dict(plain=50,wire=49)]}
        self.assertEqual(counterfactual(rows,{'a'},200)['saved'],1)
        self.assertFalse(counterfactual(rows,{'a'},200)['advance'])
        rows['b'][0]['wire']=40
        self.assertTrue(counterfactual(rows,{'a'},200)['advance'])
        rows['b'][0]['wire']=51
        self.assertEqual(counterfactual(rows,{'a'},200)['saved'],-1)
