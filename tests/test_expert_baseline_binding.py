import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_expert_budget import replay_budget_baseline


class ExpertBaselineBindingTests(unittest.TestCase):
    def test_pretrained_requires_a_baseline_even_with_an_original_report(self):
        with self.assertRaisesRegex(ValueError, 'baseline'):
            replay_budget_baseline(SimpleNamespace(baseline=None, baseline_library=None), 'pretrained')

    def test_old_fixture_report_is_still_readable_without_baseline(self):
        self.assertIsNone(replay_budget_baseline(SimpleNamespace(baseline=None, baseline_library=None), 'fixture'))

    def test_reject_a_swapped_original_or_package_before_tensor_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for name in ('package','original','other'):(base/name).mkdir()
            for field in ('original','package'):
                args=SimpleNamespace(baseline=base, baseline_library=base/'lib', original=base/'original',
                                     package=base/'package')
                setattr(args,field,base/'other')
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'same baseline'):
                    replay_budget_baseline(args, 'pretrained')
