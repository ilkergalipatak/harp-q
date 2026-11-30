import unittest
import numpy as np

from harpq.qgroup import channel_order, reorder_chunks, gains, page_budget
from harpq.anchor_packets import encode_stripe, decode_stripe


class GroupTests(unittest.TestCase):
    def test_smaller_frames_pay_alignment_and_never_exceed_baseline(self):
        self.assertEqual(page_budget(128), (135168,28))
        self.assertEqual(page_budget(8), (12288,308))
        for width in (1,4,8,16,32,64,128):
            f,k=page_budget(width)
            self.assertLessEqual(f*k,3784704)
            self.assertGreater(f*(k+1),3784704)
        with self.assertRaises(ValueError):page_budget(3)

    def test_equal_capacity_and_stable_ties(self):
        sig = np.tile(np.eye(2, dtype="u1"), (4, 1))
        p = channel_order(sig, 4)
        self.assertEqual(sorted(p.tolist()), list(range(8)))
        for group in p.reshape(2, 4):
            self.assertEqual(len(set(group % 2)), 1)
        np.testing.assert_array_equal(channel_order(sig * 0, 4), np.arange(8))
        with self.assertRaises(ValueError):
            channel_order(sig, 3)

    def test_all_prefixes_preserve_exact_rows(self):
        rng = np.random.default_rng(136)
        src = [encode_stripe(rng.normal(size=(128, 256))) for _ in range(2)]
        p = rng.permutation(256)
        new = reorder_chunks(src, 256, p)
        for d in range(1, 5):
            mat = lambda blocks: np.vstack([decode_stripe(b[:d], 256) for b in blocks])
            np.testing.assert_array_equal(mat(new)[np.argsort(p)], mat(src))
        with self.assertRaises(ValueError):
            reorder_chunks(src, 256, p * 0)

    def test_real_three_stage_source_does_not_need_an_unbought_w8_file(self):
        rng=np.random.default_rng(322)
        src=[encode_stripe(rng.normal(size=(128,128)))[:3] for _ in range(2)]
        p=rng.permutation(256)
        result=reorder_chunks(src,128,p)
        self.assertEqual(reorder_chunks(result,128,np.argsort(p)),src)
        with self.assertRaises(ValueError):reorder_chunks([src[0],src[1][:2]],128,p)

    def test_ratio_of_sums_and_gate(self):
        arms = {k: [[10, 4, 20, 13], [30, 19, 40, 24]] for k in ("causal", "oracle")}
        arms["static"] = [[10, 2, 20, 17], [30, 8, 40, 33]]
        v = gains(arms)
        self.assertAlmostEqual(v["hidden"]["causal"], 23/40)
        self.assertAlmostEqual(v["down"]["causal"], 1-37/60)
        self.assertTrue(v["passed"])
