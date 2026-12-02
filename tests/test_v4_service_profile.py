import unittest
from harpq.v4_service_profile import partition, signature


class ServiceProfileTest(unittest.TestCase):
    def test_host_is_exhaustive_but_device_spans_are_not_added(self):
        step={'ns':101,'profile':{'ns':{'parent_fence':11,'other':90},
                                   'calls':{'parent_fence':64},'cuda_ms':{'parent_upload':[90.]}}}
        wall,stream=partition(step,{'parent_fence':64},{'parent_upload':1})
        self.assertEqual(sum(wall.values()),101)
        self.assertEqual(stream,{'parent_upload':90.})
        for bad in (float('nan'),-1):
            step['profile']['cuda_ms']['parent_upload']=[bad]
            with self.assertRaises(ValueError):partition(step,{'parent_fence':64},{'parent_upload':1})

    def test_unaccounted_wall_and_missing_spans_rejected(self):
        s={'ns':5,'profile':{'ns':{'a':2,'other':4},'calls':{'a':1},'cuda_ms':{}}}
        with self.assertRaises(ValueError):partition(s,{'a':1},{})
        s['ns']=6
        with self.assertRaises(ValueError):partition(s,{'a':2},{})
        with self.assertRaises(ValueError):partition(s,{'a':1},{'ffn':1})

    def test_submission_timing_can_vary_but_completed_ranges_and_faults_cannot(self):
        bill=[2,4,4,5,4,8192]
        def sig(bill,bad=False):
            return signature([[bill,'a'*64,bad]])
        self.assertEqual(sig(bill),sig([1,4,4,1,4,8192]))
        for bad in ([0,0,4,1,4,8192],[1,4,4,1,3,8192]):
            with self.assertRaises(ValueError):sig(bad)
        with self.assertRaises(ValueError):sig(bill,True)
