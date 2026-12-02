import unittest
from harpq.rank_budget import validate_budget, step_ids, FREE


class RankBudget(unittest.TestCase):
    def test_admission_is_explicit(self):
        for g in (2, 4):
            validate_budget(g, ['decode-queue', 'decode-full', FREE])
            validate_budget(g, ['dev-learned'])
        for g, arms in [(3, [FREE]), (4, ['dev-ordinary']), (4, []), (True, [FREE])]:
            with self.assertRaises(ValueError): validate_budget(g, arms)

    def test_self_fed_has_no_suffix_and_no_off_by_one(self):
        p=list(range(16)); preds=list(range(10,26))
        self.assertEqual(step_ids(FREE,p,[],0),p)
        self.assertEqual(step_ids(FREE,p,preds,16),[25])
        self.assertEqual(step_ids(FREE,p,preds+[88],17),[88])
        for ids, hist in [(p+[99],preds),(p,preds[:-1])]:
            with self.assertRaises(ValueError):step_ids(FREE,ids,hist,16)
        self.assertEqual(step_ids('decode-queue',p+[99],preds,16),[99])

    def test_legacy_fit_still_consumes_64_supplied_then_its_own_output(self):
        ids=list(range(64)); pred=[243]*63+[881]
        self.assertEqual(step_ids('learned',ids,pred[:63],63),[63])
        self.assertEqual(step_ids('learned',ids,pred,64),[881])
        self.assertEqual(step_ids('learned',ids,pred+[11,22,33],67),[33])
