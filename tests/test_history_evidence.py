import unittest
from scripts.check_history_cli import compare


class CliEvidenceTests(unittest.TestCase):
    def test_panel_ledger_drops_only_finished_rows(self):
        from harpq.history_lookup import panel_layout, PANEL_ROWS
        records={str(r):dict(tokens=[2]) for r in PANEL_ROWS}
        records['11']['tokens']=[8,2];records['59']['tokens']=[8,7,2]
        schedule=panel_layout(records)
        self.assertEqual(schedule[:16],[('prompt',list(PANEL_ROWS),p) for p in range(1,17)])
        self.assertEqual(schedule[16:],[('decode',[11,59],17),('decode',[59],18)])

    def test_gate_requires_every_committed_token_and_all_traffic(self):
        base=dict(token_ids=[1,2],traffic=dict(prompt={'x':8},decode={'bytes':4}))
        alt=dict(base,history_verify=dict(decode_passes=1,proposed=1,accepted=1,accepted_eos=True))
        a={i:dict(base,continuation='abc') for i in range(2)}
        b={i:dict(alt,continuation='abc') for i in range(2)}
        self.assertEqual(compare(a,b)[0]['tokens'],[1,2])
        for patch in [dict(token_ids=[1,3]),dict(traffic=dict(prompt={'x':8},decode={})),
                      dict(history_verify=dict(decode_passes=1,proposed=1,accepted=1))]:
            with self.assertRaises(ValueError):compare(a,b | {1:dict(b[1],**patch)})
