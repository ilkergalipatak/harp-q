import unittest
from harpq.history_lookup import propose, replay_lookup


class HistoryLookupTests(unittest.TestCase):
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
