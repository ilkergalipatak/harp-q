import unittest
from harpq.history_lookup import propose, replay_lookup, verify_greedy, bounded_draft


class HistoryLookupTests(unittest.TestCase):
    def test_many_causal_targets_preserve_full_greedy_history_and_every_retained_kv(self):
        import random
        from harpq.history_lookup import stream_verified
        accepted=rejected=early=0
        for seed in range(64):
            rng=random.Random(seed);prompt=[rng.randrange(3,7) for _ in range(10)]
            table=[rng.randrange(3,7) for _ in range(16)]
            def target(h):
                if seed%3==0 and len(h)==16+seed%6:return 2
                return table[(4*h[-2]+h[-1]+(len(h)%6==0))%16]
            limit=1+seed%32;ref=[]
            while len(ref)<limit and (not ref or ref[-1]!=2):ref.append(target(prompt+ref))
            cache=prompt.copy();published=[]
            def advance(ids):
                result=[]
                for token in ids:cache.append(token);result.append(target(cache))
                return result
            def crop(n):
                del cache[n:]
                self.assertEqual(cache,(prompt+ref)[:n])
            got,s=stream_verified(prompt,ref[0],limit,advance,crop,published.append)
            self.assertEqual((got,published,cache),(ref,ref,prompt+ref[:-1]))
            accepted+=s['accepted'];rejected+=s['proposed']-s['accepted'];early+=got[-1]==2
        self.assertTrue(min(accepted,rejected,early)>0)

    def test_breadth_panel_scores_early_eos_without_imputing_full_length(self):
        from harpq.history_lookup import panel_summary, PANEL_ROWS
        self.assertEqual(PANEL_ROWS,(3,11,19,27,35,43,51,59))
        rec={str(r):dict(prompt=[8]*16,tokens=[2]) for r in PANEL_ROWS}
        s=panel_summary(rec)
        self.assertEqual((s['output_tokens'],s['serial_passes'],s['saved_passes'],s['follow_up']),(8,0,0,False))
        rec['3']['tokens']=[4]*32
        s=panel_summary(rec)
        self.assertGreater(s['saved_passes'],0);self.assertFalse(s['follow_up'])
        del rec['11']
        with self.assertRaises(ValueError):panel_summary(rec)

    def test_stream_commits_cache_before_publication_and_rolls_back_unused_columns(self):
        from harpq.history_lookup import stream_verified
        log=[];targets=iter([[5,42,7],[2]])
        def advance(inputs):
            log.append(('forward',inputs));return next(targets)
        def crop(n):log.append(('keep',n))
        def emit(t):log.append(('out',t))
        tokens,stats=stream_verified([8,9,5,6,7,10,8],9,4,advance,crop,emit)
        self.assertEqual(log,[('out',9),('forward',[9,5,6]),('keep',9),('out',5),('out',42),
                              ('forward',[42]),('keep',10),('out',2)])
        self.assertEqual((tokens,stats),([9,5,42,2],dict(decode_passes=2,proposed=2,accepted=1)))
        log.clear()
        self.assertEqual(stream_verified([7],2,4,advance,crop,emit)[0],[2]);self.assertEqual(log,[('out',2)])

    def test_failed_verification_never_publishes_draft(self):
        from harpq.history_lookup import stream_verified
        out=[]
        def fail(n):raise RuntimeError('failed to crop')
        with self.assertRaises(RuntimeError):
            stream_verified([8,9,5,6,7,10,8],9,3,lambda ids:[5,42],fail,out.append)
        self.assertEqual(out,[9])

    def test_missing_residual_discards_group_then_continues_serially(self):
        from harpq.history_lookup import stream_verified
        out=[];pos=[];calls=[];eligible=True
        def step(ids):
            nonlocal eligible
            calls.append(ids)
            if len(ids)>1:eligible=False;return None
            return [5 if len(calls)==2 else 2]
        tokens,stats=stream_verified([8,9,5,6,7,10,8],9,5,step,pos.append,out.append,lambda:eligible)
        self.assertEqual((tokens,out),([9,5,2],[9,5,2]))
        self.assertEqual((calls,pos),([[9,5,6,7],[9],[5]],[7,8,9]))
        self.assertEqual(stats,dict(decode_passes=3,proposed=3,accepted=0))

    def test_copied_eos_has_no_extra_bonus_or_phantom_pass(self):
        from harpq.history_lookup import stream_verified
        tokens,s=stream_verified([8,9,2,10,8],9,8,lambda ids:[2,50],lambda pos:None,lambda t:None)
        self.assertEqual((tokens,s),([9,2],dict(decode_passes=1,proposed=1,accepted=1,accepted_eos=True)))

    def test_panel_drafter_does_not_know_future_early_stop(self):
        prompt=[8,9,2,10,8]
        r=replay_lookup(prompt,[9,2],limit=32)
        self.assertEqual(r['groups'],[dict(proposed=[2],accepted=1,emitted=[2])])
        for tokens,limit in [([9,3],32),([9,2],1)]:
            with self.assertRaises(ValueError):replay_lookup(prompt,tokens,limit=limit)

    def test_live_target_is_authoritative_and_stops_at_eos(self):
        for draft, target, result in [
            ([],[14],([14],0)), ([8,9],[7,9,6],([7],0)),
            ([8,9],[8,7,6],([8,7],1)), ([8,9],[8,9,6],([8,9,6],2)),
            ([8,2],[8,2,6],([8,2],2)), ([8,9],[2,9,6],([2],0))]:
            self.assertEqual(verify_greedy(draft,target),result)
        for draft,target in [([8],[]),([1,2,3,4],[1]*5),([],[True]),([],[32000])]:
            with self.assertRaises(ValueError):verify_greedy(draft,target)

    def test_budget_leaves_room_for_target_decision(self):
        h=[8,9,5,6,7,10,8,9]
        self.assertEqual([bounded_draft(h,n) for n in (1,2,5)],[[],[5],[5,6,7]])
        with self.assertRaises(ValueError):bounded_draft(h,0)

    def test_audit_rejects_uncropped_or_unverified_artifacts(self):
        from harpq.history_lookup import committed_groups
        h=[8,9,5,6,7,10,8]
        trace=[dict(prior=7,trial=11,keep=9,draft=[5,6,7],target=[5,42,7,8],emitted=[5,42],accepted=1),
               dict(prior=9,trial=10,keep=10,draft=[],target=[2],emitted=[2],accepted=0)]
        self.assertEqual(committed_groups(h,[9,5,42,2],trace,32),([4,1],[9,10]))
        for patch in (dict(keep=11),dict(emitted=[5,6]),dict(target=[5,6,7,8]),dict(prior=8)):
            with self.assertRaises(ValueError):
                committed_groups(h,[9,5,42,2],[dict(trace[0],**patch),trace[1]],32)

    def test_no_matching_suffix_no_guess_and_copy_cannot_cross_into_current_suffix(self):
        self.assertEqual(propose([4,5,6,7]),[])
        self.assertEqual(propose([4,5,4,5]),[])
        self.assertEqual(propose([4,5,8,4,5]),[8])

    def test_longer_suffix_beats_a_more_recent_shorter_one_and_eos_ends_a_proposal(self):
        self.assertEqual(propose([9,4,5,11,2,19,4,5,20,9,4,5]),[11,2])

    def test_no_proposal_reads_future_and_first_disagreement_stops_credit(self):
        prompt=[8,9,5,6,7,10,8];tokens=[9,5,42,11]
        s=replay_lookup(prompt,tokens)
        self.assertEqual(s['groups'][0],dict(proposed=[5,6],accepted=1,emitted=[5,42]))
        self.assertEqual(s['predicted_passes'],2)
        self.assertEqual(s['serial_passes'],3)
        self.assertEqual(replay_lookup(prompt,[9,50,51,52])['groups'][0]['proposed'],[5,6])
