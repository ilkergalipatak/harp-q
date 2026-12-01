import unittest


class UnpackTierTests(unittest.TestCase):
    def test_tiers_are_from_six_sources_not_bytes_or_time(self):
        from harpq.marian_unpack_tiers import groups
        self.assertEqual(groups(bytes([0]*6+[2]*6+[1]*6+[0,2,2,1,2,1]+[0]*6)),[0,1,2,3])
        for bad in (bytes([0]*7),bytes([2]*6+[3]*6),b''):
            with self.assertRaises(ValueError):groups(bad)

    def test_document_paired_interaction_and_exact_coverage(self):
        from harpq.marian_unpack_tiers import summarize
        # Two segments per document, different source mix and segment lengths.
        docs=list(range(40))*2
        bins=[[0,1,1,2,3,3]]*40+[[1,1,2,2]]*40
        ns=10**6
        e=[[[10*ns]*len(g) for g in bins] for _ in range(2)]
        f=[[[ns*(9 if t<2 else 7) for t in g] for g in bins] for _ in range(2)]
        result=summarize(docs,bins,e,f)
        self.assertEqual(result['positions'],400)
        self.assertEqual(result['ms_any_minus_no_file'],2)
        self.assertEqual(result['ci95'],[2,2])
        self.assertEqual(result['direction'],'greater_with_file')
        self.assertEqual(result['bins']['gpu']['positions'],40)
        self.assertFalse(result['bins']['gpu']['support'])
        self.assertEqual(result['eager_total_ns'],8000*ns)
        with self.assertRaises(ValueError):summarize(docs,bins,e,[f[0],f[1][:-1]])
