import unittest
from scripts.check_history_cli import compare


class CliEvidenceTests(unittest.TestCase):
    def test_gate_requires_every_committed_token_and_all_traffic(self):
        base=dict(token_ids=[1,2],traffic=dict(prompt={'x':8},decode={'bytes':4}))
        alt=dict(base,history_verify=dict(decode_passes=1,proposed=1,accepted=1,accepted_eos=True))
        a={i:dict(base,continuation='abc') for i in range(2)}
        b={i:dict(alt,continuation='abc') for i in range(2)}
        self.assertEqual(compare(a,b)[0]['tokens'],[1,2])
        for patch in [dict(token_ids=[1,3]),dict(traffic=dict(prompt={'x':8},decode={})),
                      dict(history_verify=dict(decode_passes=1,proposed=1,accepted=1))]:
            with self.assertRaises(ValueError):compare(a,b | {1:dict(b[1],**patch)})
