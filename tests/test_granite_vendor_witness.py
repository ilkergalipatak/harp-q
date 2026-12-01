import io
import unittest

import numpy as np

from harpq.granite_vendor_witness import cases, compare


class VendorWitnessTests(unittest.TestCase):
    def test_operand_views_reject_wrong_width_and_tail(self):
        from harpq.granite_vendor_witness import operands
        size=16*(64+2*64+2+2*64)
        raw=b'\x02'+np.arange(size,dtype='<u2').tobytes()
        [(n,rep,q,k,g,v)]=list(operands(io.BytesIO(raw),[(2,4)]))
        self.assertEqual((n,rep,q.shape,k.shape,g.shape,v.shape),
                         (2,4,(1,16,1,64),(1,16,2,64),(1,16,1,2),(1,16,2,64)))
        self.assertEqual(int(k.flat[0]),1024);self.assertEqual(int(v.flat[-1]),size-1)
        for bad in (b'\x01'+raw[1:],raw[:-1],raw+b'!'):
            with self.assertRaises(ValueError):list(operands(io.BytesIO(bad),[(2,4)]))

    def test_32_sentinel_cannot_hide_a_later_difference_or_an_omitted_case(self):
        from harpq.granite_vendor_witness import summarize_late
        rows=[dict(length=n,rep=r,qk=0,av=0) for n,r in cases(late64=True)]
        self.assertTrue(summarize_late(rows)["products_pass"])
        rows[-1]["av"]=1
        out=summarize_late(rows)
        self.assertTrue(out["sentinel_exact"]);self.assertFalse(out["products_pass"])
        self.assertEqual(out["discrepancies"]["64"],dict(qk=0,av=1))
        with self.assertRaises(ValueError):summarize_late(rows[:-1])

    def test_long_extension_keeps_32_sentinel_and_every_late_length(self):
        panel=list(cases(late64=True))
        self.assertEqual(panel,[(n,rep) for n in range(32,65) for rep in range(8)])
        self.assertEqual(sum(16*(n+64) for n,_ in panel),473088)

    def test_fixed_panel_covers_all_lengths_and_six_same_coordinate_permutations(self):
        panel = list(cases())
        self.assertEqual(len(panel), 32 * 8 + 4 * 6)
        self.assertEqual([n for n, rep in panel if rep == 0], list(range(1, 33)))
        self.assertEqual([n for n, rep in panel if rep == 13], [13, 23, 24, 25])

    def test_sign_bit_difference_and_wrong_framing_cannot_pass(self):
        panel = [(1, 0), (24, 8)]
        count = sum(16 * (n + 64) for n, _ in panel)
        a = np.zeros(count, '<u2')
        b = a.copy()
        b[16 + 3] = 0x8000
        b[-1025] = 1
        def diff(raw):
            return compare(io.BytesIO(a.tobytes()), io.BytesIO(raw), panel)
        self.assertEqual(diff(b.tobytes()), [
            {'length': 1, 'rep': 0, 'qk': 0, 'av': 1},
            {'length': 24, 'rep': 8, 'qk': 1, 'av': 0}])
        for raw in (a.tobytes()[:-2], a.tobytes() + b'x'):
            with self.assertRaises(ValueError):
                diff(raw)
