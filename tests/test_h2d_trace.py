import unittest

from harpq.streamed_transfers import h2d_geometry


class H2DTraceTests(unittest.TestCase):
    # CPU entry, GPU start/end, bytes, stream, correlation ID
    events = [(1, 3, 9, 128, 13, 80), (5, 9, 19, 64, 13, 82),
              (19, 25, 29, 128, 15, 92)]

    def test_same_engine_serialization_is_not_queue_depth_one(self):
        r = h2d_geometry(self.events)
        self.assertEqual((r['count'], r['bytes'], r['active_ns'], r['union_ns']), (3, 320, 20, 20))
        self.assertEqual(r['outstanding_at_entry'], {1: 2, 2: 1})
        self.assertEqual(r['by_size'][128], dict(copies=2, active_ns=10))
        self.assertEqual(r['streams'], 2)
        # Stream handle numbering is not part of the replay identity.
        renamed = [(a,b,c,d,s+11,f) for a,b,c,d,s,f in self.events]
        self.assertEqual(r['order_sha256'], h2d_geometry(renamed)['order_sha256'])
        joined = [(a,b,c,d,13,f) for a,b,c,d,s,f in self.events]
        self.assertNotEqual(r['order_sha256'], h2d_geometry(joined)['order_sha256'])

    def test_keeps_cross_stream_overlap_and_rejects_invalid_witness(self):
        self.assertEqual(h2d_geometry([(1,2,12,1,0,1),(3,4,9,1,1,2)])['union_ns'],10)
        for rows in ([], [(4,3,8,1,0,2)], [(1,3,3,1,0,2)], [(1,2,4,0,0,2)],
                     [self.events[0],self.events[0]], list(reversed(self.events))):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                h2d_geometry(rows)

    def test_single_slot_replay_refuses_to_serialize_a_pipelined_run(self):
        from harpq.streamed_transfers import serial_copy_sizes
        rows = [(1,2,5,128,17,1),(5,8,13,64,17,2)]
        self.assertEqual(serial_copy_sizes(rows,h2d_geometry(rows)),[128,64])
        for case in (self.events, [rows[0],(5,8,13,64,18,2)]):
            with self.assertRaises(ValueError):serial_copy_sizes(case,h2d_geometry(case))
        with self.assertRaises(ValueError):
            serial_copy_sizes(rows,dict(h2d_geometry(rows),order_sha256='0'*64))

    def test_gate_uses_equal_bytes_and_reports_all_three_not_the_best(self):
        from harpq.streamed_transfers import copy_rate_gate
        r = h2d_geometry([(1,2,12,64,3,1)])
        runs = [h2d_geometry([(1,2,2+n,64,4,1)]) for n in (7,8,9)]
        result = copy_rate_gate(r,runs)
        self.assertEqual(result['meets_80pct'],[False,True,True])
        self.assertFalse(result['all_meet'])
        for bad in (runs[:2],runs[:2]+[dict(runs[2],order_sha256='different')]):
            with self.assertRaises(ValueError):copy_rate_gate(r,bad)
