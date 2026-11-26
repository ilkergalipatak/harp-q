import unittest
import numpy as np

from harpq.mixtral_phase import GROUPS, choose, depths, check_history, gate, packet_plan


class PhaseTests(unittest.TestCase):
    def test_slices_are_fixed_disjoint_and_warmup_excluded(self):
        data=np.arange(64*65).reshape(64,65)
        xs=choose(data)
        self.assertEqual(xs.shape,(7,14))
        np.testing.assert_array_equal(xs[0],data[0,16:30])
        np.testing.assert_array_equal(xs[1:],data[[5,15,25,35,45,55],16:30])
        data[15]=data[5]
        with self.assertRaises(ValueError):choose(data)

    def test_switch_is_at_first_decode_and_ablation_cannot_leak_later(self):
        self.assertEqual(GROUPS,(6,)+(1,)*8)
        self.assertEqual([depths(42,i) for i in (0,6,7,13)],[4,2,2,2])
        with self.assertRaises(ValueError):depths(24,6)

    def test_kv_witness_rejects_rebuilding_prefill_or_using_high_for_decode(self):
        k=np.zeros((1,1,14,1));hi=np.ones_like(k);lo=k.copy()
        v=np.concatenate((hi[:,:,:6],lo[:,:,6:]),axis=2)
        check_history({'key':k,'value':v},{'key':k,'value':hi},{'key':k,'value':lo})
        for bad in (hi,lo):
            with self.assertRaises(ValueError):
                check_history({'key':k,'value':bad},{'key':k,'value':hi},{'key':k,'value':lo})

    def test_gate_fails_on_quality_or_any_slow_round(self):
        self.assertTrue(gate(7,9,100,98,[100]*3,[99]*3)['pass'])
        self.assertFalse(gate(7,10,100,98,[100]*3,[99]*3)['pass'])
        self.assertFalse(gate(7,9,100,98,[100]*3,[99,100,98])['pass'])

    def test_direct_trace_high_stages_only_in_prefill_even_for_late_decode(self):
        from types import SimpleNamespace
        from harpq.checkpoint_block import ATTN,expert_names
        names=[*ATTN,*expert_names(1),*expert_names(2)]
        layouts={n:SimpleNamespace(chunk_count=1) for n in names}
        packets={(n,s,0):('harpq_extent',1,j,s*4096,4096) for j,n in enumerate(names) for s in range(4)}
        rows=[[2,1]]*14
        stream=list(packet_plan(42,3,rows,layouts,packets))
        marker=('harpq_moe_end',42,0)
        pages=packets[ATTN[2],3,0],packets[ATTN[3],2,0]
        for page in pages:
            self.assertIn(page,stream[:stream.index(marker)])
            self.assertNotIn(page,stream[stream.index(marker):])
        self.assertEqual(stream[-1],('harpq_moe_end',42,13))
        with self.assertRaises(ValueError):list(packet_plan(42,3,rows[:-1],layouts,packets))
