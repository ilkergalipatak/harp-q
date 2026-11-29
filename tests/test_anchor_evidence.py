import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_mistral_anchor import inventory
from harpq.mistral_spec import names


class AnchorEvidence(unittest.TestCase):
    def test_exact_full_mistral_geometry_and_physical_accounting(self):
        m={}
        for n in names(True)[0]:
            row,col=4096,4096
            if 'k_proj' in n or 'v_proj' in n: row=1024
            if 'gate_proj' in n or 'up_proj' in n: row=14336
            if 'down_proj' in n: col=14336
            # All trained Mistral payload lengths already fall on page boundaries.
            size=[row*(col//4+(col//64 if i==0 else 0))+(row//128)*4096 for i in range(4)]
            m[n]=dict(shape=[row,col],size=size)
        w2=inventory(m,'1'); w4=inventory(m,'2')
        self.assertLess(w2['payload'],w4['payload'])
        self.assertEqual(w4['weights'],6979321856)
        self.assertEqual(w4['payload'],w4['weights']//2+w4['weights']//64)
        self.assertLess(w4['payload'],w4['read'])
        self.assertLess(w4['read'],inventory(m,'mixed')['read'])
        m['model.layers.0.self_attn.q_proj']['size'][0]-=4096
        with self.assertRaises(ValueError): inventory(m,'2')
