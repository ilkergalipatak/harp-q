import unittest

import numpy as np

from harpq.protected_jit import serve_layer, verify_reads
from harpq.protected_seek import verify_seek_reads


class ProtectedJitTest(unittest.TestCase):
    def test_seekable_bundled_upper_is_paid_even_if_not_selected(self):
        mask = np.array([[True, False], [False, True]])
        bundled = np.array([[False, True], [False, True]])
        ix = {(k,s):(k*8192,4096,b"") for k in range(4) for s in (0,1)}
        order = [(0,0),(1,0),(0,1),(2,0),(3,0)]
        reads = [(-1,-1,0,4096)]+[(k,s,*ix[k,s][:2]) for k,s in order]
        bill = verify_seek_reads(mask, bundled, reads, ix, 4096, (1,1))
        self.assertEqual((bill["mandatory"],bill["marginal"],bill["total"]), (16384,4096,24576))
        self.assertEqual((bill["bundled_unselected"],bill["separate_upgrades"]), (1,1))
        with self.assertRaises(ValueError):
            verify_seek_reads(mask, bundled, reads+[(3,1,24576,4096)], ix, 4096, (1,1))
    def test_purchase_before_upgrade_retains_correct_parent_without_reread(self):
        log = []
        def low(k):
            log.append(("low", k))
            return str(k), k + 1
        def pick(i, paid):
            np.testing.assert_array_equal(paid, [[4., 5., 6.]])
            log.append(("commit", i))
            return np.array([[True, False, True]])
        def high(k, ticket):
            self.assertEqual(ticket, str(k))
            log.append(("refine", k))
            return 100 + k
        mask, outputs = serve_layer(1, 3, low, float, pick, high)
        self.assertEqual(mask.tolist(), [True, False, True])
        self.assertEqual(outputs, [103, 5, 105])
        self.assertEqual(log, [("low", 3), ("low", 4), ("low", 5), ("commit", 1),
                               ("refine", 3), ("refine", 5)])

    def test_full_file_bill_rejects_extra_missing_reordered_and_wrong_extent(self):
        mask = np.array([[True, False], [False, True]])
        ix = {(k, s): ((k+1)*4096, (s+1)*4096, b"") for k in range(4) for s in range(3)}
        order = [(0,0),(0,1),(1,0),(1,1),(0,2),(2,0),(3,0),(3,1)]
        trace = [(-1,-1,0,4096)] + [(k,s,*ix[k,s][:2]) for k,s in order]
        bill = verify_reads(mask, trace, ix, 4096, (1,1))
        self.assertEqual(bill["marginal"], 5*4096)
        self.assertEqual(bill["stage_reads"], [4,3,1])
        self.assertEqual(bill["total"], sum(row[-1] for row in trace))
        for bad in (trace[:-1], trace + [trace[-1]], trace[:1] + trace[:0:-1],
                    [*trace[:-1], (3,1,0,8192)]):
            with self.assertRaises(ValueError):
                verify_reads(mask, bad, ix, 4096, (1,1))
        with self.assertRaises(ValueError):
            verify_reads(~mask, trace, ix, 4096, (1,1))
