import unittest


class PrefillOwnershipTest(unittest.TestCase):
    def test_only_a_complete_physical_chain_inside_the_lease_counts(self):
        from harpq.prefill_ownership import chain
        h2d=[(22,24,60,'h2d'),(25,29,40,'h2d')]
        other=[(32,33,32,'other_copy'),(34,35,32,'other_copy'),(37,39,0,'emit')]
        def check(events):return chain(events,20,31,36,40,100)
        self.assertEqual(check(h2d+other), (22,29,39))
        for events in (h2d+other[:2],h2d+other[1:],h2d[1:]+other,
                       h2d+[other[0],other[0],other[2]],h2d+other+other[-1:],
                       [(19,24,60,'h2d'),h2d[1],*other],
                       [h2d[0],(23,29,40,'h2d'),*other],
                       h2d+other[:2]+[(38,41,0,'emit')]):
            with self.subTest(events=events),self.assertRaises(ValueError):check(events)
