import unittest
import numpy as np
from harpq.granite_native_cache import slot_map,clock_gate
from harpq.granite_cache_replay import expected_trace
from harpq.granite_rtn_placement import replay


class NativeCacheTests(unittest.TestCase):
    def test_tight_slots_and_prior_sources_match_an_independent_byte_bill(self):
        ranks=np.tile(np.arange(31,-1,-1),(24,1))
        tiers=np.frombuffer(slot_map(ranks,True,width=1),np.uint8).reshape(24,32)
        np.testing.assert_array_equal(tiers,np.tile([0]*29+[2,2,1],(24,1)))
        self.assertFalse(any(slot_map(ranks,False,width=1)))
        with self.assertRaises(ValueError):slot_map(ranks,True,width=3)
        ids=np.tile(np.arange(24,32),(7,24,1))
        trace,per,owned=expected_trace(ids,ranks,1)
        self.assertEqual([v[2] for v in trace[0][0][0]],["disk"]*8)
        self.assertEqual([v[2] for v in trace[0][0][1]],["disk"]*5+["ram","ram","gpu"])
        bill=replay(ids[None],ranks,1,2)
        self.assertEqual(per.sum(0).tolist(),[bill["file"],bill["h2d"]])
        self.assertEqual(owned.tolist(),[bill["gpu_peak"],bill["ram_peak"]])

    def test_map_uses_layer_ranking_not_expert_id_and_checks_every_rank(self):
        ranks=np.tile(np.arange(31,-1,-1),(24,1))
        tiers=np.frombuffer(slot_map(ranks,True),np.uint8).reshape(24,32)
        self.assertEqual(tiers[2].tolist(),[0]*26+[2]*4+[1]*2)
        self.assertFalse(any(slot_map(ranks,False)))
        ranks[0,31]=1
        with self.assertRaises(ValueError):slot_map(ranks,True)

    def test_cannot_hide_a_slow_repeat_or_request_or_missing_timing(self):
        a=np.full((4,4,2,7),100_000_000,dtype=np.int64);a[1:3]=70_000_000
        a[:,:,:,:4]=5_000_000
        self.assertTrue(all(c["pass"] and c["n"]==24 for c in clock_gate(a)))
        a[1,:,1,4:]=101_000_000
        self.assertFalse(clock_gate(a)[1]["pass"])
        with self.assertRaises(ValueError):clock_gate(a[:,:3])
