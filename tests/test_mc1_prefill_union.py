import unittest
from hashlib import sha256
import numpy as np

from harpq.mc1_band_device import leaf_wire
from harpq.mc1_prefill_union import union_ids, group_wire, row_fingerprints


class SharedLeaf(unittest.TestCase):
    def test_prefix_coverage_never_merges_different_layers(self):
        from harpq.mc1_prefill_union import prefix_coverage
        routes=np.array([[[0,1],[0,1]],[[0,1],[2,3]],[[2,3],[0,1]]])
        self.assertEqual(prefix_coverage(routes,4),[4,6,8])
        with self.assertRaises(ValueError):prefix_coverage(np.array([[[1,1]]]),4)
        with self.assertRaises(ValueError):prefix_coverage(np.array([[[-1,0]]]),4)

    def test_shared_body_keeps_a_different_precision_map_for_each_row(self):
        routes = [[0, 3], [1, 3], [], [1, 3]]
        ids = union_ids(routes, 4)
        self.assertEqual(ids, [0, 1, 3])
        bodies = {i: bytes([17+i])*4096 for i in ids}
        wire = group_wire(bodies, routes, 256, 256)
        maps = np.frombuffer(wire[:4*4096], '<i4').reshape(4, 1024)
        np.testing.assert_array_equal(maps[:, :4], [[0,-1,-1,2], [-1,1,-1,2], [-1]*4, [-1,1,-1,2]])
        self.assertTrue((maps[:, 4:]==-1).all())
        self.assertEqual(wire[4*4096:], b''.join(bodies.values()))
        one = {i:bodies[i] for i in routes[0]}
        self.assertEqual(group_wire(one, routes[:1], 256, 256), leaf_wire(one, 256, 256))
        expected = [sha256(leaf_wire({i:bodies[i] for i in row}, 256, 256)).hexdigest() for row in routes]
        self.assertEqual(row_fingerprints(wire, 4, 256, 256), expected)
        for off, value in [(0, 17), (4*5, 0), (4096+4, 0), (0, -2)]:
            bad = bytearray(wire); bad[off:off+4] = value.to_bytes(4, 'little', signed=True)
            with self.assertRaises(ValueError):
                row_fingerprints(bytes(bad), 4, 256, 256)

    def test_only_explicit_missing_file_can_drop_nonempty_union(self):
        self.assertEqual(group_wire({}, [[1], [0]], 256, 128, absent=True), b'')
        self.assertEqual(group_wire({}, [[], []], 256, 128), b'')
        self.assertEqual(row_fingerprints(b'', 2, 256, 128), [sha256(b'').hexdigest()]*2)
        for v in ({}, {1:b'x'*4096}, {0:b'x', 1:b'x'*4096}):
            with self.assertRaises(ValueError):
                group_wire(v, [[0], [1]], 256, 128)
        with self.assertRaises(ValueError):
            group_wire({0:b'x'*4096}, [[0]], 256, 128, absent=True)
        for bad in ([], [[-1]], [[1,0]], [[0,0]], [[True]], [[2]], [[]]*17):
            with self.assertRaises(ValueError):
                union_ids(bad, 2)
