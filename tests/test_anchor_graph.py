import unittest
import numpy as np

from harpq.packet_anchor import encode, decode, gpu_blocks
from harpq.anchor_graph import expected_io, drift


class AnchorGraphTests(unittest.TestCase):
    def test_source_guard_grants_only_two_specific_regular_files(self):
        from harpq.anchor_graph import register_anchor_paths
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            d=Path(tmp).resolve();(d/'anchor').mkdir();a=d/'anchor/base.pack';b=d/'anchor/low.pack'
            a.touch();b.touch();allowed={d/'common.pack'}
            register_anchor_paths(allowed,d)
            self.assertEqual(allowed,{d/'common.pack',a,b})
            b.unlink();b.symlink_to(a)
            with self.assertRaises(ValueError):register_anchor_paths(set(),d)

    def test_packed_coarse_is_authenticated_upper_bits_not_an_invented_child(self):
        rng=np.random.default_rng(51)
        raw=rng.integers(0,256,(2200,144),dtype='u1')
        raw[:,:4]=np.array([.5,.25],'<f2').view('u1')
        base,child=encode(raw,5)
        lowfree=gpu_blocks(base,None,5)
        np.testing.assert_array_equal(lowfree[:,:16],raw[:,:16])
        np.testing.assert_array_equal(lowfree[:,16:],raw[:,16:]&0xcc)
        np.testing.assert_array_equal(gpu_blocks(base,child,5),raw)
        with self.assertRaises(ValueError):decode(base,None,5,raw=True)
        with self.assertRaises(ValueError):gpu_blocks(base,None,4)

    def test_cold_admission_and_equal_warm_retention_have_distinct_read_bills(self):
        for arm in ('full','partial','warm'):
            self.assertEqual(expected_io(arm,0)[0],32219136 if arm=='full' else 31350784)
            self.assertEqual(expected_io(arm,9)[0],30482432 if arm=='partial' else 31350784)
            self.assertEqual(expected_io(arm,0)[2],0)
            self.assertEqual(expected_io(arm,1)[2],4)
        with self.assertRaises(ValueError):expected_io('warm',10)

    def test_kv_newest_slot_is_separate_from_original_eight(self):
        ref=np.zeros((1,8,17,128),'<f4')
        new=ref.copy();new[0,0,0,0]=2;new[0,0,-1,0]=3
        self.assertEqual(drift(ref.tobytes(),new.tobytes(),17),(13.,4.,9.,3.))
