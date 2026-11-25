import unittest

from harpq.extent_runs import Packet, spans, checked_projection


class ExtentRunsTest(unittest.TestCase):
    def test_native_misses_must_match_projection_order_and_counters(self):
        packets = [Packet('m', 0, i, 'base', i*4096, 4096) for i in range(3)]
        row = ['m', 1, 3, 8192, 123, 1, 0]  # one GPU hit (index 1)
        self.assertEqual(checked_projection(iter([packets[0], packets[2]]), row), packets[::2])
        for bad in ([packets[0]], packets[:1]*2, packets[::2][::-1],
                    [packets[0], Packet('n', 0, 2, 'base', 8192, 4096)],
                    [packets[0], Packet('m', 1, 2, 'r1', 8192, 4096)]):
            with self.assertRaises(ValueError):
                checked_projection(iter(bad), row)
        with self.assertRaises(ValueError):
            checked_projection(iter(packets[::2]), ['m', 1, 3, 12288, 123, 1, 0])

    def test_merge_only_consecutive_requested_chunks_of_same_matrix_and_stage(self):
        # Includes a physical hole, an omitted (cache-hit) chunk with no physical
        # hole, a matrix boundary, a stage boundary and a pack boundary.
        packets = [Packet(*row) for row in [
            ('a', 0, 0, 'base', 0, 4096), ('a', 0, 1, 'base', 4096, 4096),
            ('a', 0, 2, 'base', 12288, 4096), ('a', 0, 4, 'base', 16384, 4096),
            ('b', 0, 0, 'base', 20480, 4096), ('b', 1, 1, 'base', 24576, 4096),
            ('b', 1, 2, 'other', 28672, 4096)]]
        self.assertEqual([(p.offset, p.size) for p in spans(packets, 16384, 4)],
                         [(0, 8192), (12288, 4096), (16384, 4096),
                          (20480, 4096), (24576, 4096), (28672, 4096)])

    def test_bounds_and_baseline_replay(self):
        packets = [Packet('a', 1, i, 'r1', i * 8192, 8192) for i in range(5)]
        for cap, count, expected in [(24576, 4, [24576, 16384]), (65536, 2, [16384, 16384, 8192]),
                                      (65536, 1, [8192] * 5)]:
            self.assertEqual([p.size for p in spans(packets, cap, count)], expected)
        for cap, count in [(4096, 2), (4097, 4), (8192, 0)]:
            with self.assertRaises(ValueError):
                list(spans(packets, cap, count))
        with self.assertRaises(ValueError):
            list(spans([Packet('x', 0, 0, 'base', 1, 4096)], 4096, 1))
