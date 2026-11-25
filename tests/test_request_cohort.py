import unittest

from harpq.request_cohort import groups_by_length, live_rows, projection_rows
from harpq.cohort_evidence import round_timings, lane_errors
import numpy as np


class RequestCohortTests(unittest.TestCase):
    def test_never_pads_or_concatenates_different_histories(self):
        self.assertEqual(groups_by_length([4,10,4,4,10],2),[(0,2),(3,),(1,4)])
        for lengths,width in (([],2),([0],2),([True],2),([4]*9,2),([4],9)):
            with self.assertRaises(ValueError):groups_by_length(lengths,width)

    def test_only_opt_in_may_flatten_multiple_independent_rows(self):
        self.assertEqual(projection_rows((2,4,128),128,True,True),8)
        self.assertEqual(projection_rows((1,8,128),128,True,False),8)
        for shape,prefill,cohort in (((2,1,128),True,False),((3,3,128),True,True),
                ((1,2,128),False,False),((1,1,129),True,True),((2,0,128),True,True)):
            with self.assertRaises(ValueError):projection_rows(shape,128,prefill,cohort)

    def test_eos_removes_local_rows_without_renumbering_request_ids(self):
        self.assertEqual(live_rows((7,0,3),[2,12,2],2),([1],(0,)))
        self.assertEqual(live_rows((0,),[2],2),([],()))
        with self.assertRaises(ValueError):live_rows((0,1),[2],2)

    def test_throughput_clock_starts_only_after_both_first_tokens(self):
        events=[[r,8,10*k+r+10] for k in range(4) for r in (0,1)]
        got=round_timings(events,2)
        self.assertEqual(got['ttft_ns'],[8,9])
        self.assertEqual(got['warm_ns'],30)
        self.assertEqual(got['intertoken_ns'],[[10]*3,[10]*3])
        with self.assertRaises(ValueError):round_timings(events[:-1],2)
        with self.assertRaises(ValueError):round_timings(events[:1]*2+events[2:],2)

    def test_numerical_oracle_detects_swapped_histories_not_just_last_token(self):
        y=np.zeros((2,3,4),np.float32)
        y[0,0,1]=1;y[1,0,2]=1;y[:,-1,3]=1
        self.assertEqual(lane_errors(y,y.copy()),[0.,0.])
        with self.assertRaises(ValueError):lane_errors(y[::-1],y)
        bad=y.copy();bad[1,1,3]=np.nan
        with self.assertRaises(ValueError):lane_errors(bad,y)
