import unittest


class StreamSpanTest(unittest.TestCase):
    def test_probe_records_actual_byte_count_for_each_read_source_only(self):
        import io
        import json
        from harpq.stream_spans import Probe
        sink=io.StringIO(); probe=Probe(43,sink);probe.begin(1)
        labels=('read','read_common','read_coupled','read_tail','check_tail')
        for label in labels:
            self.assertEqual(probe.wrap(label,lambda: 4096)(),4096)
        probe.finish(1,10,20)
        events=json.loads(sink.getvalue())[4]
        self.assertEqual([(k,n) for k,_,_,n in events],list(zip(labels,(4096,4096,4096,4096,0))))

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

    def test_reports_host_time_without_any_device_work_not_summed_intersections(self):
        from harpq.stream_spans import without_device
        # Overlapping kernels/copies cover [6,14]; three disjoint host spans.
        self.assertEqual(without_device([(3,8),(9,14),(18,22)],[(6,10),(8,14)]),7)
        self.assertEqual(without_device([],[(6,10)]),0)
