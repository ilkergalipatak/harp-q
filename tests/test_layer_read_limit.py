import unittest
from contextlib import nullcontext
from types import SimpleNamespace

from harpq.forward_read_limit import LayerReadLimit


class Layer:
    hook = None

    def register_forward_pre_hook(self, hook):
        self.hook = hook
        return SimpleNamespace(remove=lambda: setattr(self, 'hook', None))


class Session:
    unit = 4096
    quotes = (10 * unit, 42 * unit, 74 * unit)
    guard = None

    def aligned_read_quotes(self):
        return self.quotes

    def begin_read_limit(self, guard):
        assert self.guard is None
        self.guard = guard

    def end_read_limit(self):
        charged, self.guard = self.guard, None
        return charged


class Rows(nullcontext):
    quote = charged = returned = 4096


class LayerReadLimitTests(unittest.TestCase):
    def setUp(self):
        self.layers = [Layer() for _ in range(32)]
        self.state = SimpleNamespace(prefix=1, counts={})
        self.s = Session()

    def run_limit(self, cap, forward=None):
        p = LayerReadLimit(cap, self.layers, self.s.unit)
        def traverse():
            prefixes = []
            for layer in self.layers:
                layer.hook(layer, ())
                prefixes.append(self.state.prefix)
            # Compute charge from executed stages, independently of guard.
            self.state.counts['ssd_physical'] = self.s.quotes[1] + prefixes.count(3) * self.s.unit
            return [i for i, value in enumerate(prefixes) if value == 3]
        executed = p.run(self.s, self.state, 'decode', (0,), 1, forward or traverse, row_request=Rows())
        self.assertIsNone(self.s.guard)
        self.assertEqual(self.state.prefix, 1)
        self.assertTrue(all(layer.hook is None for layer in self.layers))
        self.assertFalse(p.stable_for_draft(self.s))
        step, = p.steps
        self.assertEqual(step['w6_layers'], executed)
        self.assertEqual(step['combined_charged'], self.state.counts['ssd_physical'] + Rows.quote)
        self.assertLessEqual(step['combined_charged'], cap)
        return step

    def test_each_block_boundary_includes_rows_and_is_nested(self):
        base = self.s.quotes[1] + Rows.quote
        previous = []
        for n in range(33):
            step = self.run_limit(base + n * self.s.unit)
            chosen = step['w6_layers']
            self.assertEqual(len(chosen), n)
            self.assertTrue(set(previous) <= set(chosen))
            self.assertEqual(step['prefix'], 2 if n == 0 else 3 if n == 32 else None)
            if n:
                self.assertEqual(self.run_limit(base + n * self.s.unit - 1)['w6_layers'], previous)
            if n == 4:
                self.assertEqual(chosen, [0, 8, 16, 24])
            previous = chosen
        with self.assertRaisesRegex(ValueError, 'fits'):
            self.run_limit(base - 1, self.fail)
        self.assertIsNone(self.s.guard)

    def test_missing_optional_stage_and_inconsistent_native_quote(self):
        self.s.quotes = self.s.quotes[:2]
        self.assertEqual(self.run_limit(1 << 32)['w6_layers'], [])
        self.s.quotes += (self.s.quotes[1] + 31 * self.s.unit,)
        with self.assertRaisesRegex(ValueError, 'stage cost'):
            self.run_limit(1 << 32, self.fail)
        self.assertIsNone(self.s.guard)

    def test_generator_opt_in_is_limited_to_sealed_single_request_w4_w6(self):
        from harpq.forward_read_limit import check_layer_profile
        from harpq.repaired_envelope import DEMAND_TABLE
        good=dict(model='mistral-repaired',history_verify=False,aligned_read_budget_bytes=4<<30,
                  eligible_prefixes=[3,2],embedding_row_index='rows.idx',extent_reads=True,
                  trusted_demand_sha256=DEMAND_TABLE)
        check_layer_profile(SimpleNamespace(**good),cohort=False)
        for key,bad in [('model','mistral'),('history_verify',True),('aligned_read_budget_bytes',None),
                        ('eligible_prefixes',[1,2,3]),('eligible_prefixes',[2,2,3]),('embedding_row_index',None),
                        ('extent_reads',False),('trusted_demand_sha256','bad')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_layer_profile(SimpleNamespace(**(good|{key:bad})),cohort=False)
        with self.assertRaises(ValueError):
            check_layer_profile(SimpleNamespace(**good),cohort=True)

    def test_interrupted_forward_removes_hooks_and_ends_native_guard(self):
        def interrupted():
            self.layers[0].hook(None, ())
            raise LookupError('interrupted')
        with self.assertRaises(LookupError):
            self.run_limit(1 << 32, interrupted)
        self.assertIsNone(self.s.guard)
        self.assertEqual(self.state.prefix, 1)
        self.assertTrue(all(layer.hook is None for layer in self.layers))
