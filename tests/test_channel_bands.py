import hashlib
import unittest
import numpy as np
from harpq.channel_bands import band_frame, band_part, open_band, pick
from harpq.w2_first import encode, decode, table


class ChannelBands(unittest.TestCase):
    def test_changing_routes_reuse_file_identity_without_dropping_repeated_reads(self):
        from harpq.channel_bands import index_requests
        files,plans=index_requests([[('base',),('b',)],[('base',),('c',)],[('base',),('b',)]])
        self.assertEqual(files,[('base',),('b',),('c',)])
        self.assertEqual(plans,[[0,1],[0,2],[0,1]])
        with self.assertRaises(ValueError):index_requests([[('b',),('b',)]])

    def test_bundle_keeps_four_framed_ranges_identical_and_ordered(self):
        from harpq.channel_bands import split_bundle
        frames=[bytes([i])*143360 for i in range(4)]
        pins=[hashlib.sha256(v).hexdigest() for v in frames]
        self.assertEqual(split_bundle(b''.join(frames),pins),frames)
        for blob in (b''.join(frames[::-1]),b''.join(frames)[:-1]):
            with self.assertRaises(ValueError):split_bundle(blob,pins)

    def test_columns_reproduce_original_progressive_dictionary_at_all_prefixes(self):
        x=np.random.default_rng(21).normal(size=(128,384)).astype('f4')
        tags=('g0','t1','t2','t3');p=encode(x,'t',table(x,'t'))
        for band in range(3):
            parts=[band_part(v,tag,384,band) for tag,v in zip(tags,p)]
            for d in range(1,5):
                np.testing.assert_array_equal(decode(parts[:d],'t',128),decode(p[:d],'t',384)[:,128*band:128*(band+1)])

    def test_band_binds_name_column_stage_parent_and_padding(self):
        parent=hashlib.sha256(b'base').digest();name='model.layers.0.mlp.down_proj'
        b=bytes(4384);f=band_frame(name,2,1,parent,b)
        self.assertEqual(len(f)%4096,0);self.assertEqual(open_band(f,name,2,1,parent,len(b)),b)
        for args in [(name,3,1,parent),(name,2,2,parent),(name,2,1,bytes(32))]:
            with self.assertRaises(ValueError):open_band(f,*args,len(b))
        with self.assertRaises(ValueError):open_band(f[:-1]+b'x',name,2,1,parent,len(b))

    def test_selector_uses_whole_groups_stable_ties(self):
        x=np.zeros(384,'f4');x[130]=-3
        self.assertEqual(pick(x,2).tolist(),[0,1])
        with self.assertRaises(ValueError):pick(x,4)
