from itertools import combinations
import unittest

import numpy as np

from harpq.global_channels import choose, pack, unpack


class GlobalChannelsTest(unittest.TestCase):
    def test_step_weighted_global_not_two_per_group(self):
        energy = np.ones(64)
        energy[[0, 1]] = 4
        np.testing.assert_array_equal(choose(energy, [1, 5], 4), [32, 33, 34, 35])
        with self.assertRaises(ValueError):
            choose(energy, [1, np.nan], 4)

    def test_exhaustive_canonical_ranks_and_invalid_values(self):
        wires = set()
        for ids in combinations(range(7), 3):
            wire = pack(ids, 7)
            wires.add(wire)
            self.assertEqual(unpack(wire, 7, 3), ids)
        self.assertEqual(wires, {bytes([i]) for i in range(35)})
        for wire in (b'', b'\x23', b'\x00\x00'):
            with self.assertRaises(ValueError):
                unpack(wire, 7, 3)
        for ids in ([1, 1], [2, 1], [-1, 4], [2, 7], [1.5, 4]):
            with self.assertRaises(ValueError):
                pack(ids, 7)

    def test_actual_geometry_and_extremes(self):
        for ids in (range(256), range(3840, 4096), range(0, 4096, 16)):
            wire = pack(ids, 4096)
            self.assertEqual(len(wire), 173)
            self.assertEqual(unpack(wire, 4096, 256), tuple(ids))
