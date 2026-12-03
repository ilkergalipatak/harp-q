import unittest
import numpy as np
from harpq.gate_transport import base_blocks,base_bytes,high_digits,native_bytes,sample_cells,charges,parts,records


class GateTransport(unittest.TestCase):
    def test_role_layout_and_protected_digit_reconstruction(self):
        rng=np.random.default_rng(141)
        orig=rng.integers(0,256,(2048,144),dtype='u1')
        halves=orig[:,16:].reshape(-1,4,32)
        digits=np.stack([halves&15,halves>>4],axis=2).reshape(128,4096)
        hi=orig.copy();hi[:,16:] &= 0xcc
        b=base_bytes(hi)
        np.testing.assert_array_equal(base_blocks(b),hi)
        np.testing.assert_array_equal(high_digits(hi),digits>>2)
        flag=np.tile(np.arange(32)<2,128);pack=lambda a:np.packbits(a,bitorder='little').tobytes()
        mid=pack((digits>>1)&1)+pack(digits[:,flag]&1);tail=pack(digits[:,~flag]&1)
        self.assertEqual(native_bytes(b,mid,tail,flag),orig.tobytes())
        with self.assertRaises(ValueError):native_bytes(b,mid,tail[:-1],flag)

    def test_sampling_preserves_entire_cache_and_layer_population(self):
        cells=sample_cells()
        self.assertEqual(sum(w for _,w,_ in cells),448)
        self.assertEqual(sum(w for _,w,hit in cells if hit),50)
        self.assertEqual(len({k for k,_,_ in cells}),len(cells))
        self.assertEqual(charges(2,True,4096,8192,4096,20480),(9*12288+6*4096,6*20480))
        with self.assertRaises(ValueError):charges(3,False,4096,8192,4096,20480)

    def test_body_records_reject_short_invalid_and_extra_fields(self):
        body=records([b'a',b'bcd'])
        self.assertEqual(list(parts(body,2)),[b'a',b'bcd'])
        for bad in (body[:-1],body+b'!',bytes(4)+body[4:],body[:2]):
            with self.assertRaises(ValueError):list(parts(bad,2))
