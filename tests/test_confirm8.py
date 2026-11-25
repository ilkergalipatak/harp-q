import unittest

from harpq.history_lookup import confirmation_cases


class ConfirmationTests(unittest.TestCase):
    def test_all_eight_pairs_have_frozen_order_and_no_favourability_filter(self):
        rows=[3,11,19,27,35,43,51,59]
        self.assertEqual(confirmation_cases(),[(row,lane,'A') for i,row in enumerate(rows)
            for lane in (('verify','serial') if i%2 else ('serial','verify'))])
