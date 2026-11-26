import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_mixtral_traffic import verify_trace


class MoEReadWitnessTests(unittest.TestCase):
    def test_dense_top_two_restricts_expert_packets_in_each_forward(self):
        from types import SimpleNamespace
        from audit_pretrained_moe_reads import routed_packet_plan
        from harpq.checkpoint_block import ATTN,expert_names
        names=[*ATTN,*(n for e in range(8) for n in expert_names(e))]
        layouts={n:SimpleNamespace(chunk_count=1) for n in names}
        records={(n,s,0):('harpq_extent',1,i+1,4096*s,4096)
                 for i,n in enumerate(names) for s in range(4)}
        rows=[[2,0],[0,2],[7,2],[0,1]]
        trace=list(routed_packet_plan(2,rows,layouts,records))
        cut=trace.index(('harpq_moe_begin',2,3))
        last={t[2] for t in trace[cut:] if t[0]=='harpq_extent'}
        self.assertEqual(last,{names.index(n)+1 for n in (*ATTN,*expert_names(0),*expert_names(1))})
        self.assertEqual(len(trace),4+2*(4+3*3)+2*(4+2*3))
        self.assertNotIn(records[expert_names(7)[0],0,0],trace[cut:])
        for p,rr in [(0,rows),(5,rows),(1,rows[:3]),(1,rows[:3]+[[7,7]])]:
            with self.assertRaises(ValueError):list(routed_packet_plan(p,rr,layouts,records))

    plan=[('harpq_moe_begin',3,3),('harpq_extent',17,203,0,4096),('harpq_moe_end',3,3)]
    ok=['harpq_moe_begin 3 3','harpq_extent 17 203 0 4096','harpq_moe_end 3 3']

    def test_exact_expert_packet_inside_decode_window(self):
        self.assertEqual(verify_trace(['library warning',*self.ok],iter(self.plan)),None)

    def test_same_length_wrong_expert_offset_or_window_is_not_parity(self):
        for text in ([self.ok[0],self.ok[1].replace('203','204'),self.ok[2]],
                     [self.ok[0],self.ok[1].replace(' 0 ',' 4096 '),self.ok[2]],
                     self.ok[1:],self.ok+[self.ok[1]],self.ok[:1]+self.ok[2:],
                     [self.ok[0].replace('3 3','3 0'),*self.ok[1:]],
                     [self.ok[0],'harpq_readv 17 203 0 4096',self.ok[2]]):
            with self.subTest(text=text),self.assertRaises(ValueError):verify_trace(text,iter(self.plan))
