import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class OverlapStudy(unittest.TestCase):
    def test_portable_roster_keeps_worker_evidence_not_weights_or_duplicate_scores(self):
        from export_granite_overlap_evidence import members
        qual=set(members(False));both=set(members(True))
        self.assertLess(qual,both)
        for phase,prefix in [(qual,'confirmation/wide/q-ahead'),(both,'regression/tight/p3-framed')]:
            for suffix in ('-idle.json','/period.json','/scope.json','/native.log'):
                self.assertIn(prefix+suffix,phase)
            self.assertFalse(any(n.endswith(('io.txt','.bin','.safetensors')) or n.startswith('pack/') for n in phase))
        self.assertNotIn('clock-result.json',qual)
        self.assertIn('clock-result.json',both)

    def test_fixed_order_and_two_cohorts_not_mixed_in_clock(self):
        from granite_compact_overlap import roster
        self.assertEqual(roster(False),[(p,b,'q-ahead') for p in ('regression','confirmation') for b in ('tight','wide')])
        self.assertEqual(roster(True),[('regression',b,f'p{i}-{arm}') for b,seq in (
            ('tight',['framed','compact','compact','framed']),('wide',['compact','framed','framed','compact']))
            for i,arm in enumerate(seq)])

    def test_same_quantized_inputs_and_traffic_required_before_timing(self):
        from granite_compact_overlap import same_output
        row=dict.fromkeys(('scores','routes','history_sha','inputs','map_sha','prompt_sha','io'),'ok')
        same_output(row,row)
        for field in row:
            with self.assertRaises(ValueError):same_output(row,row|{field:'different'})
