import unittest
from harpq.history_lookup import propose, replay_lookup, verify_greedy, bounded_draft


class HistoryLookupTests(unittest.TestCase):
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
