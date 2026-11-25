import unittest
from harpq.repaired_envelope import case, receipt, spans, hybrid_layers


class RepairedEnvelopeTests(unittest.TestCase):
    def test_conventional_quality_uses_the_timed_model_split(self):
        self.assertEqual(hybrid_layers('q4_k_m'),14)
        self.assertEqual(hybrid_layers('q6_k'),10)
        with self.assertRaises(ValueError):hybrid_layers('harp')

    def test_same_memory_and_prompt_policy_for_three_arms(self):
        for host in (2,4):
            self.assertEqual([case(host,k)[0] for k in ('harp','q4','q6')],[host]*3)
        self.assertEqual(case(4,'harp'),(4,1280,True))
        self.assertEqual(case(2,'harp'),(2,256,True))
        self.assertEqual(case(2,'q6'),(2,256,False))
        for host,k in [(3,'harp'),(4,'w4')]:
            with self.assertRaises(ValueError):case(host,k)

    def test_new_receipt_replaces_part_ancestry_without_modifying_original(self):
        old=dict(parts={'q':'old'},manifest_sha256='a',shared={'norm':'x'})
        family=dict(original='orig',manifest='b')
        result=receipt(old,family,{'q':{'manifest':'new'}})
        self.assertEqual((old['parts'],result['parts'],result['manifest_sha256'],result['parent_receipt']),
                         ({'q':'old'},{'q':'new'},'b','orig'))
        with self.assertRaises(ValueError):receipt(old,family,{})

    def test_historical_precision_is_per_position_not_per_generated_token(self):
        self.assertEqual(spans(2,19),[(0,19,2)])
        self.assertEqual(spans(4,64),[(0,8,2),(8,64,3)])
        with self.assertRaises(ValueError):spans(4,7)
