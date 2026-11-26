import unittest
from types import SimpleNamespace

from harpq.mlp_read_limit import DownReadLimit, PREFIXES, SAVED, STAGE
from harpq.repaired_envelope import PACKAGE


class MlpReadTests(unittest.TestCase):
    def test_history_needs_one_precision_for_all_one_to_four_row_requests(self):
        head=32000*4096*2;row=5*4096
        costs=[i*STAGE for i in (0,1,2,3)]
        session=SimpleNamespace(aligned_read_quotes=lambda:tuple(costs))
        def allowed(limit,prefix,*,second=True,delta=0,fallback=0,head_charge=head):
            p=DownReadLimit(limit,PACKAGE,second_ram=second)
            self.assertFalse(p.stable_for_draft(session))
            p.steps.append(dict(quotes=[c+delta for c in costs],row_io={'charged':row},
                                head_io={'charged':head_charge},fallback_projections=fallback,
                                prefix=prefix,**({'policy':'gate4_up6_down8'} if prefix is None else {})))
            return p.stable_for_draft(session)
        full=costs[2]+head
        self.assertTrue(allowed(full+4*row,None))  # last possible disjoint quartet fits
        self.assertFalse(allowed(full+4*row-1,None))
        self.assertFalse(allowed(full+row,2))  # individual rows would promote
        self.assertTrue(allowed(full-1,2))     # W6 cannot fit even with free rows
        for changes in (dict(second=False),dict(delta=4096),dict(fallback=1),dict(head_charge=head-4096)):
            self.assertFalse(allowed(full+4*row,None,**changes))

    def test_verified_history_profile_needs_both_opt_ins(self):
        from harpq.mlp_read_limit import check_down_profile
        from harpq.repaired_envelope import DEMAND_TABLE
        a=SimpleNamespace(model='mistral-repaired',prefix=2,budget=None,cache_mib=[1152,1280],
                          history_verify=True,spread_w6_layers=False,aligned_read_budget_bytes=4<<30,
                          eligible_prefixes=[2,3],embedding_row_index='rows.idx',extent_reads=True,compact_ram=True,
                          stream_output_head='head',trusted_demand_sha256=DEMAND_TABLE,
                          second_stage_ram=True,redistribute_mlp_w6=True)
        check_down_profile(a,False)
        for k,v in (('redistribute_mlp_w6',False),('second_stage_ram',False),('cache_mib',[256,1280])):
            with self.assertRaises(ValueError):check_down_profile(SimpleNamespace(**(vars(a)|{k:v})),False)

    def test_second_credit_is_only_on_the_first_refinement_not_the_next_two(self):
        costs=[0,STAGE-345419776,2*STAGE-345419776,3*STAGE-345419776]
        p=DownReadLimit(4<<30,PACKAGE,second_ram=True);s=SimpleNamespace(prefix=2)
        self.assertEqual(p._admit(costs,costs,s)[0],costs[2]-SAVED)
        for invalid in ([0,STAGE+4096], [0,-4096], [0,STAGE-1], [*costs[:2],costs[2]-4096]):
            with self.assertRaises(ValueError):p._admit(invalid,invalid,s)
        with self.assertRaises(ValueError):DownReadLimit(4<<30,PACKAGE)._admit(costs,costs,s)

    def test_generator_profile_only_accepts_validated_single_stream_placements(self):
        from harpq.mlp_read_limit import check_down_profile
        from harpq.repaired_envelope import DEMAND_TABLE
        base=dict(model='mistral-repaired',prefix=2,budget=None,cache_mib=[1152,1280],
                  history_verify=False,spread_w6_layers=False,aligned_read_budget_bytes=4<<30,
                  eligible_prefixes=[2,3],embedding_row_index='rows.idx',extent_reads=True,compact_ram=True,
                  stream_output_head='head',trusted_demand_sha256=DEMAND_TABLE)
        for mem in ([1152,256],[1152,1280]):
            check_down_profile(SimpleNamespace(**(base|dict(cache_mib=mem))),False)
        check_down_profile(SimpleNamespace(**base,second_stage_ram=True,redistribute_mlp_w6=True),False)
        with self.assertRaisesRegex(ValueError,'redistribut'):
            check_down_profile(SimpleNamespace(**base,second_stage_ram=True),False)
        for key,bad in [('model','tiny'),('cache_mib',[704,1280]),('budget','zero'),('compact_ram',False),
                        ('aligned_read_budget_bytes',3<<30),('eligible_prefixes',[2,3,4]),('extent_reads',False),
                        ('stream_output_head',None),('embedding_row_index',None),('trusted_demand_sha256','wrong'),
                        ('spread_w6_layers',True),('history_verify',True),('prefix',4)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_down_profile(SimpleNamespace(**(base|{key:bad})),False)
        with self.assertRaises(ValueError):check_down_profile(SimpleNamespace(**base),True)

    def test_exact_w6_boundary_does_not_spend_savings_on_an_unadmitted_layer(self):
        costs=[STAGE*i for i in (1,2,3,4)];rows=4096;combined=[v+rows for v in costs]
        state=SimpleNamespace(prefix=2)
        for limit,want in ((combined[2]-1,2),(combined[2],None)):
            policy=DownReadLimit(limit,PACKAGE)
            quote,d,scope=policy._admit(costs,combined,state)
            self.assertEqual(d['prefix'],want)
            with scope:
                if want is None:
                    self.assertEqual(quote,costs[2]-SAVED)
                    self.assertEqual(len(state.matrix_prefixes),224)
                    for name,p in state.matrix_prefixes.items():
                        self.assertEqual(p,4 if name.endswith('.down_proj') else 2 if name.endswith('.gate_proj') else 3)
                else:self.assertEqual(quote,costs[1])
            self.assertFalse(hasattr(state,'matrix_prefixes'))

    def test_missing_fourth_stage_and_failure_leave_state_intact(self):
        costs=[STAGE*i for i in (1,2,3,4)]
        p=DownReadLimit(4*STAGE,PACKAGE);s=SimpleNamespace(prefix=3)
        self.assertEqual(p._admit(costs[:3],costs[:3],s)[1]['prefix'],3)
        with self.assertRaisesRegex(RuntimeError,'projection'):
            with p._admit(costs,costs,s)[2]:
                self.assertIs(s.matrix_prefixes,PREFIXES)
                raise RuntimeError('projection')
        self.assertFalse(hasattr(s,'matrix_prefixes'))
        with self.assertRaises(ValueError):p._admit([*costs[:3],costs[3]+4096],costs,s)
        with self.assertRaises(ValueError):DownReadLimit(4*STAGE,'other package')
