import unittest
import numpy as np
from harpq.checkpoint_block import block_layout, checkpoint_calls, compare_block, export_sizes, TOKEN_IDS
from harpq.mixtral_plan import block_tensors


class CheckpointBlockTests(unittest.TestCase):
    def test_router_union_bounds_use_attention_once_and_distinct_experts_once(self):
        from harpq.checkpoint_block import route_geometry
        layout=block_layout(256,512,4,2)
        g=route_geometry(layout)
        a,e=g['attention_one_stage'],g['expert_one_stage']
        self.assertEqual(g['w4_per_layer']['one_position'],2*(a+2*e))
        self.assertEqual(g['w4_per_layer']['four_disjoint_routes'],2*(a+8*e))
        self.assertEqual(g['w4_per_layer']['four_identical_routes'],2*(a+2*e))
        self.assertEqual(2*g['w4_per_layer']['four_disjoint_routes'],export_sizes(layout)['aligned_pack_bytes'])
        self.assertGreater(g['w4_per_layer']['one_position'],g['w4_per_layer']['one_expert_dense_shape'])

    def test_complete_real_checkpoint_namespace_and_gqa_geometry(self):
        s=block_layout(4096,14336,32,8)
        self.assertEqual({n+'.weight' for n in s},block_tensors(0))
        pre='model.layers.0.'
        self.assertEqual(s[pre+'self_attn.k_proj'],(1024,4096))
        self.assertEqual(s[pre+'block_sparse_moe.experts.7.w2'],(4096,14336))
        self.assertEqual(s[pre+'block_sparse_moe.gate'],(8,4096))
        self.assertEqual(s[pre+'input_layernorm'],(4096,))
        self.assertEqual(len(TOKEN_IDS),4)

    def test_preparation_budget_uses_aligned_four_stage_packs_and_only_four_input_rows(self):
        s=export_sizes(block_layout(256,512,4,2))
        self.assertEqual(s['matrices'],28)
        self.assertEqual(s['shared_fp32_bytes'],4*(256*4+2*256+8*256))
        self.assertGreater(s['aligned_pack_bytes'],s['logical_packet_bytes'])
        self.assertEqual(s['aligned_pack_bytes']%4096,0)

    def test_only_checkpoint_named_projections_requested_in_hf_order(self):
        calls=checkpoint_calls([(7,3),(3,0),(7,0)])
        self.assertEqual([(n.split('.')[-1],rows) for n,rows in calls[:4]],
                         [(w+'_proj',3) for w in ('q','k','v','o')])
        self.assertEqual(calls[4:],[(f'model.layers.0.block_sparse_moe.experts.{e}.{w}',2)
                         for e in (0,3,7) for w in ('w1','w3','w2')])
        for bad in ((255,512,4,2),(256,512,0,2),(256,512,4,3)):
            with self.assertRaises(ValueError):block_layout(*bad)

    def test_eager_control_executes_all_eight_experts_for_every_actual_row(self):
        routes=[[5,2],[5,7],[2,7]]
        eager=checkpoint_calls(routes,all_experts=True)
        self.assertEqual(eager[:4],checkpoint_calls(routes)[:4])
        self.assertEqual(eager[4:],[(f'model.layers.0.block_sparse_moe.experts.{e}.{w}',3)
                                    for e in range(8) for w in ('w1','w3','w2')])
        self.assertEqual(len(checkpoint_calls(routes)),13)
        with self.assertRaises(ValueError):checkpoint_calls([[5,5]],all_experts=True)

    def test_hidden_match_cannot_mask_wrong_router_order_or_corrupt_kv(self):
        r=np.tile(np.arange(8,dtype='f4'),(4,1))
        v={'hidden':np.ones((4,256),'f4'),'key':np.ones((1,2,4,64),'f4'),
           'value':np.ones((1,2,4,64),'f4'),'router':r,'top2':np.tile([7,6],(4,1))}
        self.assertEqual(compare_block(v,v,v,256,4,2)['source_ordered_top2_rows'],4)
        for key in ('hidden','key','value','router','top2'):
            bad={**v,key:v[key].copy()};bad[key].flat[0]+=1
            with self.assertRaises(ValueError):compare_block(bad,v,v,256,4,2)
class SessionOracleTests(unittest.TestCase):
    def test_guard_opportunity_matches_all_784_adjacent_top2_sets_in_dispatch_order(self):
        from itertools import combinations
        from harpq.checkpoint_block import expect_sessions, session_opportunity
        pairs=list(combinations(range(8),2));hits=serial=guarded=0
        for a in pairs:
            for b in pairs:
                base=expect_sessions(a,[b],False);guard=expect_sessions(a,[b],True)
                self.assertEqual(base[0],guard[0])
                n=len(base[1])-len(guard[1]);self.assertEqual(session_opportunity(a,b),n)
                self.assertEqual(session_opportunity(a[::-1],b[::-1]),n)
                hits+=n;serial+=len(base[1]);guarded+=len(guard[1])
        self.assertEqual((hits,serial,guarded),(56,1232,1176))

    def test_warm_lookups_still_count_requests_but_only_ram_needs_h2d(self):
        from harpq.checkpoint_block import resident_call
        base=dict(requests=336,chunks=336,gpu_hits=0,ram_hits=0,weight_h2d=46799424,
                  ssd_physical=48168960,ssd_logical=46799424)
        for tier in ('gpu','ram'):
            w=resident_call(base,tier)
            self.assertEqual((w['requests'],w['chunks'],w[tier+'_hits'],w['ssd_physical'],w['ssd_logical']),
                             (336,336,336,0,0))
            self.assertEqual(w['weight_h2d'],0 if tier=='gpu' else 46799424)

    def test_protected_single_route_and_unguarded_prefill(self):
        from harpq.checkpoint_block import expect_sessions
        self.assertEqual(expect_sessions([2,6],[[0,2]],False),([0,2],[0,2]))
        self.assertEqual(expect_sessions([2,6],[[0,2]],True),([0,2],[0]))
        self.assertEqual(expect_sessions([2,6],[[0,2],[0,2]],True),([0,2],[0,2]))
