import unittest

from harpq.granite_vendor_witness import repair_gate


def panel(seed, operands, reference):
    return dict(seed=seed, operands=operands, reference=reference,
                outputs=(reference, reference))


class LateRepairGateTest(unittest.TestCase):
    def setUp(self):
        self.old = ("1" * 64, "2" * 64)
        self.replay = panel(620452, *self.old)
        self.independent = panel(620453, "3" * 64, "4" * 64)

    def test_exact_replay_and_independent_panel_admit(self):
        self.assertIs(repair_gate(self.old, [self.replay, self.independent]), True)

    def test_requires_original_and_independent_panels_in_order(self):
        for panels in ([], [self.replay], [self.independent, self.replay],
                       [self.replay, self.replay],
                       [self.replay, self.independent, self.independent]):
            with self.subTest(panels=panels), self.assertRaises(ValueError):
                repair_gate(self.old, panels)

    def test_requires_declared_seeds_and_operand_and_reference_identities(self):
        for index, replacement in (
            (0, dict(self.replay, seed=1)),
            (1, dict(self.independent, seed=2)),
            (0, dict(self.replay, operands="5" * 64)),
            (0, panel(620452, self.old[0], "5" * 64)),
            (1, dict(self.independent, operands=self.old[0])),
            (1, panel(620453, self.independent["operands"], self.old[1])),
        ):
            panels = [self.replay, self.independent]
            panels[index] = replacement
            with self.subTest(index=index, replacement=replacement), self.assertRaises(ValueError):
                repair_gate(self.old, panels)

    def test_each_panel_needs_both_matching_outputs(self):
        for index, original in enumerate((self.replay, self.independent)):
            ref = original["reference"]
            for outputs in ((), (ref,), (ref, ref, ref), ("5" * 64, ref), (ref, "5" * 64)):
                panels = [self.replay, self.independent]
                panels[index] = dict(original, outputs=outputs)
                with self.subTest(index=index, outputs=outputs), self.assertRaises(ValueError):
                    repair_gate(self.old, panels)

    def test_malformed_pins_cannot_pass_even_if_matching(self):
        for invalid in ("a" * 63, "x" * 64, "a" * 64 + "\n"):
            for index in (0, 1):
                for field in ("operands", "reference"):
                    panels = [self.replay.copy(), self.independent.copy()]
                    panels[index][field] = invalid
                    if field == "reference":
                        panels[index]["outputs"] = (invalid, invalid)
                    old = (panels[0]["operands"], panels[0]["reference"])
                    with self.subTest(index=index, field=field, pin=invalid), self.assertRaises(ValueError):
                        repair_gate(old, panels)

    def test_missing_fields_raise_value_error(self):
        for index in (0, 1):
            for field in self.replay:
                panels = [self.replay.copy(), self.independent.copy()]
                del panels[index][field]
                with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                    repair_gate(self.old, panels)
