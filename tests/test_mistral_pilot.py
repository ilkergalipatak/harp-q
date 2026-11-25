import unittest
from harpq.mistral_spec import names, SHARDS, check_layer_gate


class MistralSpecTests(unittest.TestCase):
    def test_exact_two_phase_inventory(self):
        layers,common=names(False)
        self.assertEqual((len(layers),len(common)),(7,2))
        full,shared=names(True)
        self.assertEqual((len(full),len(shared)),(224,67))
        self.assertTrue(layers<full and common<shared)
        self.assertEqual(sum(s for s,_ in SHARDS.values()),14483498040)

    def test_gate_rejects_missing_prefix_or_large_difference(self):
        sample={'passed':True,'prefixes':[1,2,3,4], 'elements':4096,
                'allclose':[True]*4,'calls':[7]*4, 'finite':[True]*4}
        check_layer_gate(sample)
        for field,value in [('passed',False),('allclose',[True,False,True,True]),('prefixes',[2])]:
            with self.assertRaises(ValueError): check_layer_gate(sample|{field:value})
