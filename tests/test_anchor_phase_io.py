import unittest

from harpq.anchor_phase_io import phase_io


class PhaseIOTest(unittest.TestCase):
    def test_dense_ledger_floor_is_conditional_on_fixed_pools_and_not_a_prediction(self):
        from harpq.anchor_phase_io import dense_read_floor
        self.assertEqual(dense_read_floor(17,5,4,10), {'floor':8,'gap':2})
        self.assertEqual(dense_read_floor(5,5,4,0), {'floor':0,'gap':0})
        with self.assertRaises(ValueError):dense_read_floor(17,5,4,7)

    def test_record_peak_excess_as_a_strict_failure_without_discarding_observations(self):
        from harpq.anchor_phase_io import grade_scope
        events={'max':5,'oom':0,'oom_kill':0}
        self.assertEqual(grade_scope(4096,4100,events),
                         {'peak_excess':4,'peak_ok':False,'no_pressure':False,'strict_ok':False})
        self.assertFalse(grade_scope(4096,4096,events)['strict_ok'])
        self.assertTrue(grade_scope(4096,4096,dict(events,max=0))['strict_ok'])
    def fixture(self):
        labels = ['before-cold', 'before-launch', 'event-0', 'event-1', 'event-2', 'event-3', 'exit']
        rows = [dict(label=s, at=i+10, events={'max': i}, stat={'pgmajfault': i, 'file': 200-i})
                for i, s in enumerate(labels)]
        for row, value in zip(rows[2:6], [8, 20, 24, 27]):
            row['model_read_bytes'] = value
        return rows

    def test_deltas_start_after_prefill_and_report_exceptions(self):
        x = phase_io(self.fixture(), 3, 3)
        self.assertEqual(x['warm_bytes'], [4, 3])
        self.assertEqual((x['ready_bytes'], x['prefill_bytes'], x['over_limit_steps']), (8, 12, [1]))
        self.assertEqual((x['max_before_launch'], x['max_ready'], x['max_last']), (1, 2, 5))

    def test_incomplete_overlapping_or_decreasing_samples_are_not_zero_traffic(self):
        for key, value in [('at', 10), ('label', 'event-1'), ('model_read_bytes', 1)]:
            rows = self.fixture()
            rows[4][key] = value
            with self.assertRaises(ValueError): phase_io(rows, 3, 3)
        rows = self.fixture()
        del rows[-2]['model_read_bytes']
        with self.assertRaises(ValueError): phase_io(rows, 3, 3)
