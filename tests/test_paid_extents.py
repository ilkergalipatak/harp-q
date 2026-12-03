import unittest
from harpq.paid_extents import quote, ranges


class PaidExtentTest(unittest.TestCase):
    def test_range_members_cover_exactly_the_original_frames_within_commit_barriers(self):
        trace=[(-1,-1,0,4096),(0,0,0,4096),(0,1,0,4096),(1,0,4096,4096),
               (1,1,4096,4096),(1,2,0,4096)]
        plan=ranges(trace,"split",2,8192)
        self.assertEqual([(s,off,n) for s,off,n,members in plan],
                         [(-1,0,4096),(0,0,8192),(1,0,8192),(2,0,4096)])
        recovered=[]
        for stage,off,size,members in plan:
            ends=off
            for k,s,o,n in members:
                self.assertEqual((s,o),(stage,ends))
                ends+=n
                recovered.append((k,s,o,n))
            self.assertEqual(ends,off+size)
        self.assertCountEqual(trace,recovered)
    def test_same_file_contiguous_only_and_cannot_cross_commit_or_layer(self):
        rows=[(-1,-1,0,4096),(0,0,0,4096),(0,1,0,4096),(1,0,4096,4096),(1,1,4096,4096),
              (0,2,0,4096),(1,2,8192,4096),(2,0,8192,4096),(3,0,12288,4096),
              (2,1,8192,4096)]
        rec=quote(rows,"split",2,8192)
        self.assertEqual(rec["before"],10)
        self.assertEqual(rec["after"],7)
        self.assertEqual(rec["bytes"],40960)
        self.assertEqual(quote(rows,"split",2,4096)["after"],10)

    def test_seekable_and_rejected_partial_overlap_duplicate_unaligned(self):
        rows=[(-1,-1,0,4096),(0,0,0,4096),(1,0,4096,4096),(0,1,0,4096),(1,1,4096,4096)]
        self.assertEqual(quote(rows,"seekable",2,8192)["after"],3)
        for bad in ([*rows,rows[-1]], [*rows[:2],(1,0,0,4096)],
                    [*rows[:2],(1,0,4097,4096)], rows[1:]):
            with self.assertRaises(ValueError):
                quote(bad,"seekable",2,8192)
