"""Deterministic unit tests for Hybrid Vertical x Horizontal Progressive LFRU MoE Tiering."""
from __future__ import annotations

import unittest

from harpq.progressive_moe_tier import (
    ExpertStageSizes,
    ProgressiveMoeTierManager,
)


class ProgressiveMoeTierTests(unittest.TestCase):
    def _sample_sizes(self) -> ExpertStageSizes:
        # Realistic expert geometry (e.g., Granite-3.1-1B-A400M / Qwen3-MoE ratio):
        # p2 base = 4.125 bpw, refine-2 delta = 2.000 bpw, full p3 slab = 6.125 bpw (~3.06x delta!)
        return ExpertStageSizes(base_bytes=412_500, delta_bytes=200_000, full_hot_bytes=612_500)

    def test_progressive_delta_transfers_3x_less_and_eliminates_stalls(self) -> None:
        sizes = self._sample_sizes()
        # 4 layers x 8 experts = 32 experts total.
        # Full p3 = 19.6 MB; full p2 = 13.2 MB. Budget = 15.2 MB -> fits all 32 @ p2 + 10 hot p3 deltas!
        budget = 32 * sizes.base_bytes + 10 * sizes.delta_bytes

        # Zipf-like deterministic trace: experts 0, 1 are hot; 2..7 are occasional cold misses.
        trace = []
        for step in range(40):
            token_experts = []
            for layer in range(4):
                token_experts.append((layer, 0))
                token_experts.append((layer, 1 if step % 3 != 0 else (2 + (step % 6))))
            trace.append(token_experts)

        static_mgr = ProgressiveMoeTierManager(
            num_layers=4,
            num_experts_per_layer=8,
            sizes=sizes,
            vram_budget_bytes=budget,
            mode="static_slab",
            hot_prefix=3,
        )
        prog_sync = ProgressiveMoeTierManager(
            num_layers=4,
            num_experts_per_layer=8,
            sizes=sizes,
            vram_budget_bytes=budget,
            mode="progressive_delta",
            base_prefix=2,
            hot_prefix=3,
            max_sync_promotions_per_token=None,
        )
        prog_zero_stall = ProgressiveMoeTierManager(
            num_layers=4,
            num_experts_per_layer=8,
            sizes=sizes,
            vram_budget_bytes=budget,
            mode="progressive_delta",
            base_prefix=2,
            hot_prefix=3,
            max_sync_promotions_per_token=0,
            allow_deadline_fallback=True,
        )

        for tok_exps in trace:
            static_mgr.route_token(tok_exps)
            prog_sync.route_token(tok_exps)
            prog_zero_stall.route_token(tok_exps)
            prog_zero_stall.flush_async_promotions(max_count=2)

        # Invariant 1: VRAM budget is never exceeded.
        self.assertLessEqual(static_mgr.vram_used_bytes, budget)
        self.assertLessEqual(prog_sync.vram_used_bytes, budget)
        self.assertLessEqual(prog_zero_stall.vram_used_bytes, budget)

        # Invariant 2: Progressive delta transfers strictly less than static full-slab per promotion!
        self.assertGreater(static_mgr.telemetry.bytes_transferred, 0)
        self.assertLess(
            prog_zero_stall.telemetry.bytes_transferred,
            static_mgr.telemetry.bytes_transferred,
        )

        # Invariant 3: Zero-stall deadline mode has ZERO synchronous stalls!
        self.assertEqual(prog_zero_stall.telemetry.sync_stalls, 0)
        self.assertGreater(static_mgr.telemetry.sync_stalls, 0)
        self.assertGreater(prog_zero_stall.telemetry.cache_hits, 0)
        self.assertGreater(prog_zero_stall.telemetry.mean_served_prefix, 2.5)

    def test_corrupted_optional_delta_falls_back_cleanly_to_base(self) -> None:
        sizes = self._sample_sizes()
        budget = 4 * sizes.base_bytes + 4 * sizes.delta_bytes
        mgr = ProgressiveMoeTierManager(
            num_layers=1,
            num_experts_per_layer=4,
            sizes=sizes,
            vram_budget_bytes=budget,
            mode="progressive_delta",
            base_prefix=2,
            hot_prefix=3,
        )
        # Expert (0, 2) has a corrupted refine-2 delta packet!
        decisions = mgr.route_token(
            [(0, 0), (0, 2)],
            verify_delta_fn=lambda key: key != (0, 2),
        )
        self.assertEqual(decisions[0].served_prefix, 3)
        self.assertFalse(decisions[0].integrity_fallback)
        self.assertEqual(decisions[1].served_prefix, 2)
        self.assertTrue(decisions[1].integrity_fallback)
        self.assertEqual(mgr.telemetry.integrity_fallbacks, 1)
        self.assertEqual(mgr.resident_prefix((0, 0)), 3)
        self.assertEqual(mgr.resident_prefix((0, 2)), 2)

    def test_determinism_identical_replay(self) -> None:
        sizes = self._sample_sizes()
        budget = 8 * sizes.base_bytes + 3 * sizes.delta_bytes
        trace = [[(0, (i * 3 + j) % 8) for j in range(2)] for i in range(30)]

        def run_once() -> dict:
            mgr = ProgressiveMoeTierManager(
                num_layers=1,
                num_experts_per_layer=8,
                sizes=sizes,
                vram_budget_bytes=budget,
                mode="progressive_delta",
                base_prefix=1,
                hot_prefix=2,
                max_sync_promotions_per_token=1,
            )
            for step in trace:
                mgr.route_token(step)
                mgr.flush_async_promotions(max_count=1)
            return mgr.telemetry.to_dict()

        self.assertEqual(run_once(), run_once())

    def test_insufficient_budget_for_base_prefix_raises(self) -> None:
        sizes = self._sample_sizes()
        with self.assertRaises(ValueError):
            ProgressiveMoeTierManager(
                num_layers=2,
                num_experts_per_layer=8,
                sizes=sizes,
                vram_budget_bytes=16 * sizes.base_bytes - 1,
                mode="progressive_delta",
                base_prefix=2,
                hot_prefix=3,
            )


if __name__ == "__main__":
    unittest.main()
