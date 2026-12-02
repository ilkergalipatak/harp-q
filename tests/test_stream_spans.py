import unittest


class StreamSpanTest(unittest.TestCase):
    def test_wall_partition_and_nested_verification_are_not_double_billed(self):
        from harpq.stream_spans import partition
        spans = [("read", 10, 40), ("check", 40, 60), ("sha", 43, 53),
                 ("h2d", 35, 45), ("expand", 55, 65), ("compute", 63, 70)]
        a = partition(10, 80, spans)
        self.assertEqual(a["wall"], 70)
        self.assertEqual(a["cpu"], 50)
        self.assertEqual(a["gpu"], 25)
        self.assertEqual(a["overlap"], 15)
        self.assertEqual(a["unassigned"], 10)
        self.assertEqual(a["by_kind"]["sha"], 10)

    def test_rejects_malformed_and_unaligned_events(self):
        from harpq.stream_spans import partition
        for bad in [[("diskish", 1, 4)], [("read", 0, 5)], [("h2d", 3, 3)]]:
            with self.assertRaises(ValueError):
                partition(1, 7, bad)
