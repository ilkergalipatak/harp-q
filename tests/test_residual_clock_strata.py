import unittest


class ResidualClockStrataTest(unittest.TestCase):
    def test_actual_reads_not_step_labels_define_paired_contribution(self):
        from harpq.residual_clock_strata import attribute
        # An uneven split: paired class medians alone cannot explain a request.
        rows = [(40, j, 90. if j % 2 else 120., 100., j % 2, 4096 * (j % 2))
                for j in range(1, 9)]
        rows += [(41, j, 99., 100., 0, 0) for j in range(1, 9)]
        v = attribute(reversed(rows), {40, 41})
        self.assertEqual(v['tail_read']['n'], 4)
        self.assertEqual(v['no_tail_read']['n'], 12)
        self.assertEqual(v['tail_read']['wins'], 4)
        self.assertEqual(v['no_tail_read']['wins'], 8)
        self.assertEqual(v['tail_read']['per_request_delta_ms'], -20.)
        self.assertEqual(v['no_tail_read']['per_request_delta_ms'], 36.)
        self.assertEqual(v['decode_delta_per_request_ms'], 16.)
        self.assertEqual(v['tail_read']['guest_tail_B'], 16384)
        for bad in (rows[:-1], rows + [rows[0]], [(40, 1, 90., 100., 0, 4096), *rows[1:]],
                    [(40, 1, float('nan'), 100., 1, 4096), *rows[1:]]):
            with self.assertRaises(ValueError):
                attribute(bad, {40, 41})
