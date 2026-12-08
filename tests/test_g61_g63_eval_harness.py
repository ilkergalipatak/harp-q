"""Deterministic CPU unit tests for G61-G63 evaluation reconciliation and McNemar statistics."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from reconcile_g61_g63 import mcnemar_exact_p, verify_preds


class TestG61G63EvalHarness(unittest.TestCase):
    def test_mcnemar_exact_p_identical_and_extreme(self) -> None:
        a = [True, False, True, True, False]
        same = mcnemar_exact_p(a, a)
        self.assertEqual(
            same,
            {"a_only_wins": 0, "b_only_wins": 0, "discordant": 0, "p_exact_two_sided": 1.0},
        )

        # 10 discordant pairs, all won by A -> 2 * (1 / 2^10) = 1 / 512 = 0.001953125
        ext = mcnemar_exact_p([True] * 10, [False] * 10)
        self.assertEqual(ext["a_only_wins"], 10)
        self.assertEqual(ext["b_only_wins"], 0)
        self.assertEqual(ext["discordant"], 10)
        self.assertAlmostEqual(ext["p_exact_two_sided"], round(2.0 / 1024.0, 5), places=9)

        # Balanced discordant pairs -> p = 1.0
        bal = mcnemar_exact_p([True, True, False, False], [False, False, True, True])
        self.assertEqual(bal["a_only_wins"], 2)
        self.assertEqual(bal["b_only_wins"], 2)
        self.assertEqual(bal["p_exact_two_sided"], 1.0)

    def test_verify_preds_exact_and_tamper_detection(self) -> None:
        preds = {
            "arc_easy": [
                {"id": "e0", "gold": 1, "pred_raw": 1, "pred_norm": 1},
                {"id": "e1", "gold": 0, "pred_raw": 1, "pred_norm": 0},
            ],
            "arc_challenge": [
                {"id": "c0", "gold": 2, "pred_raw": 2, "pred_norm": 2},
                {"id": "c1", "gold": 3, "pred_raw": 0, "pred_norm": 0},
            ],
            "boolq": [
                {"id": "b0", "gold": 1, "pred_raw": 1, "pred_norm": 0},
                {"id": "b1", "gold": 0, "pred_raw": 0, "pred_norm": 1},
            ],
            "hellaswag": [
                {"id": "h0", "gold": 0, "pred_raw": 0, "pred_norm": 0},
                {"id": "h1", "gold": 1, "pred_raw": 1, "pred_norm": 2},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "preds.json"
            p.write_text(json.dumps(preds))

            expected = {
                "arc_easy": {"acc": 0.5, "acc_norm": 1.0, "primary_score": 1.0},
                "arc_challenge": {"acc": 0.5, "acc_norm": 0.5, "primary_score": 0.5},
                "boolq": {"acc": 1.0, "acc_norm": 0.0, "primary_score": 1.0},
                "hellaswag": {"acc": 1.0, "acc_norm": 0.5, "primary_score": 0.5},
                "macro_avg_4task": round(float(np.mean([1.0, 0.5, 1.0, 0.5])), 4),
            }
            flags = verify_preds(p, expected)
            self.assertEqual(flags["arc_easy"], [True, True])
            self.assertEqual(flags["boolq"], [True, True])
            self.assertEqual(flags["hellaswag"], [True, False])

            bad = dict(expected)
            bad["macro_avg_4task"] = 0.9999
            with self.assertRaises(AssertionError):
                verify_preds(p, bad)


if __name__ == "__main__":
    unittest.main()
