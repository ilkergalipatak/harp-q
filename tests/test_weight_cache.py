from __future__ import annotations

import unittest

from harpq.weight_cache import CacheConfig, CacheKey, TierPolicy, WeightCachePolicy


C = 4096


def key(name="a", chunk=0, stage=0):
    return CacheKey(name, chunk, stage)


class WeightCacheTests(unittest.TestCase):
    def test_small_budget_grid_preserves_prefix_closure_and_full_slot_charges(self):
        for gpu_slots in range(5):
            for ram_slots in range(5):
                cache = WeightCachePolicy(CacheConfig(C, gpu_slots * C, ram_slots * C))
                for cycle in range(4):
                    for stage in (3, 0, 1, 2, 3):
                        for name in ("a", "İ", "z"):
                            cache.demand(key(name, cycle % 2, stage), 20 + stage)
                            for tier, slots in ((cache.gpu, gpu_slots), (cache.ram, ram_slots)):
                                state = tier.snapshot()
                                entries = {CacheKey(**e["key"]) for e in state["entries"]}
                                self.assertEqual(state["occupied_bytes"], len(entries) * C)
                                self.assertLessEqual(state["occupied_bytes"], state["high_water_bytes"])
                                self.assertLessEqual(state["high_water_bytes"], slots * C)
                                for entry in entries:
                                    self.assertTrue(all(CacheKey(entry.matrix_id, entry.chunk_index, s) in entries
                                                        for s in range(entry.stage)))
                before = cache.snapshot()
                cache.clear()
                after = cache.snapshot()
                self.assertEqual(before["sequence"], after["sequence"])
                self.assertEqual(before["counters"], after["counters"])

    def test_zero_budget_counts_sources_without_retaining_weights(self):
        cache = WeightCachePolicy(CacheConfig(C, 0, 0))
        for _ in range(2):
            event = cache.demand(key(), 20)
            self.assertEqual(event.source, "ssd")
        self.assertEqual(cache.snapshot()["gpu"]["occupied_bytes"], 0)
        self.assertEqual(cache.snapshot()["ram"]["occupied_bytes"], 0)
        self.assertEqual(cache.counters["ssd_attempts"], 2)
        self.assertEqual(cache.counters["h2d_bytes"], 40)

    def test_fitting_gpu_prefix_has_no_second_pass_weight_transfer(self):
        cache = WeightCachePolicy(CacheConfig(C, 4 * C, 0))
        for stage in range(4):
            cache.demand(key(stage=stage), 20 + stage)
        before = dict(cache.counters)
        for stage in range(4):
            self.assertEqual(cache.demand(key(stage=stage), 20 + stage).source, "gpu")
        self.assertEqual(cache.counters["gpu_hits"], 4)
        self.assertEqual(cache.counters["h2d_bytes"], before["h2d_bytes"])
        self.assertEqual(cache.counters["ssd_attempts"], 4)
        self.assertEqual(cache.gpu.snapshot()["occupied_bytes"], 4 * C)

    def test_ram_only_prefix_copies_logical_bytes_not_padding(self):
        cache = WeightCachePolicy(CacheConfig(C, 0, 4 * C))
        for _ in range(2):
            for stage in range(4):
                cache.demand(key(stage=stage), 20 + stage)
        self.assertEqual(cache.counters["ssd_attempts"], 4)
        self.assertEqual(cache.counters["ram_hits"], 4)
        self.assertEqual(cache.counters["ram_copy_bytes"], 86)
        self.assertEqual(cache.counters["h2d_bytes"], 172)

    def test_missing_ancestors_bypass_without_eviction(self):
        tier = TierPolicy(C, C)
        tier.commit(tier.plan(key("other")), 1, 20)
        before = tier.snapshot()
        decision = tier.plan(key(stage=1))
        self.assertEqual(decision.reason, "dependency")
        self.assertEqual(decision.evicted, ())
        tier.commit(decision, 2, 20)
        self.assertEqual(tier.snapshot()["entries"], before["entries"])

    def test_protected_ancestor_cannot_be_its_own_residual_victim(self):
        tier = TierPolicy(C, C)
        tier.commit(tier.plan(key()), 1, 20)
        decision = tier.plan(key(stage=1))
        self.assertEqual(decision.reason, "capacity")
        self.assertEqual(decision.evicted, ())

    def test_residual_first_eviction_cascades_and_reuses_lowest_slot(self):
        tier = TierPolicy(4 * C, C)
        for stage in range(3):
            tier.commit(tier.plan(key(stage=stage)), stage + 1, 20)
        tier.commit(tier.plan(key("b")), 4, 20)
        # The older residual 1 wins over residual 2 and either base.
        decision = tier.plan(key("c"))
        self.assertEqual(decision.evicted, (key(stage=2), key(stage=1)))
        self.assertEqual(decision.slot, 1)
        self.assertEqual(len(tier.snapshot()["entries"]), 4)  # Planning is read-only.
        tier.commit(decision, 5, 20)
        self.assertEqual(tier.snapshot()["occupied_bytes"], 3 * C)
        self.assertEqual(tier.counters["evictions"], 2)
        self.assertEqual(tier.counters["cascade_victims"], 1)

    def test_held_suffix_protects_its_ancestors(self):
        tier = TierPolicy(3 * C, C)
        for stage in range(3):
            tier.commit(tier.plan(key(stage=stage)), stage + 1, 20)
        tier.hold(key(stage=2))
        decision = tier.plan(key("b"))
        self.assertEqual(decision.reason, "capacity")
        with self.assertRaises(ValueError):
            tier.clear()
        tier.release(key(stage=2))
        self.assertEqual(tier.plan(key("b")).reason, "admit")

    def test_ties_use_unsigned_utf8_then_numeric_chunk(self):
        tier = TierPolicy(3 * C, C)
        for item in (key("İ"), key("z", 10), key("z", 2)):
            tier.commit(tier.plan(item), 1, 20)
        self.assertEqual(tier.plan(key("new")).evicted, (key("z", 2),))

    def test_stale_or_cross_tier_plan_is_rejected(self):
        first, second = TierPolicy(C, C), TierPolicy(C, C)
        plan = first.plan(key())
        with self.assertRaises(ValueError):
            second.commit(plan, 1, 20)
        first.clear()
        with self.assertRaises(ValueError):
            first.commit(plan, 1, 20)
        self.assertEqual(first.snapshot()["occupied_bytes"], 0)

    def test_failed_ssd_load_counts_attempt_but_no_admission_or_h2d(self):
        cache = WeightCachePolicy(CacheConfig(C, C, C))
        event = cache.demand(key(), 20, load_succeeded=False)
        self.assertEqual(event.source, "ssd")
        self.assertEqual(cache.counters["ssd_attempts"], 1)
        self.assertEqual(cache.counters["h2d_bytes"], 0)
        self.assertEqual(cache.gpu.snapshot()["occupied_bytes"], 0)
        self.assertEqual(cache.ram.snapshot()["occupied_bytes"], 0)

    def test_tiers_are_independent_and_gpu_hit_does_not_fill_ram(self):
        cache = WeightCachePolicy(CacheConfig(C, 2 * C, C))
        cache.demand(key("a"), 20)
        cache.demand(key("b"), 30)
        self.assertEqual(cache.demand(key("a"), 20).source, "gpu")
        self.assertFalse(cache.ram.contains(key("a")))
        cache.gpu.clear()
        self.assertEqual(cache.demand(key("b"), 30).source, "ram")

    def test_clear_is_atomic_with_held_entries_and_preserves_counters(self):
        cache = WeightCachePolicy(CacheConfig(C, C, C))
        cache.demand(key(), 20)
        before = cache.snapshot()
        cache.ram.hold(key())
        with self.assertRaises(ValueError):
            cache.clear()
        self.assertTrue(cache.gpu.contains(key()))
        cache.ram.release(key())
        cache.clear()
        cache.clear()
        self.assertEqual(cache.counters, before["counters"])
        self.assertEqual(cache.gpu.snapshot()["reserved_bytes"], C)
        self.assertEqual(cache.gpu.snapshot()["high_water_bytes"], C)

    def test_invalid_calls_and_sequence_overflow_do_not_mutate_state(self):
        cache = WeightCachePolicy(CacheConfig(C, C, C))
        cache.demand(key(), 20)
        for length in (0, -1, C + 1, True, 1.5):
            before = cache.snapshot()
            with self.assertRaises((ValueError, TypeError)):
                cache.demand(key(), length)
            self.assertEqual(cache.snapshot(), before)
        with self.assertRaises(ValueError):
            cache.demand(key(), 21)  # Same immutable key, inconsistent metadata.
        cache._sequence = (1 << 64) - 1
        before = cache.snapshot()
        with self.assertRaises(OverflowError):
            cache.demand(key(), 20)
        self.assertEqual(cache.snapshot(), before)

    def test_invalid_config_and_keys(self):
        for args in ((0, 0, 0), (1, 0, 0), (C, C + 1, 0), (C, -C, 0),
                     (True, 0, 0), (C, 1 << 64, 0), (1 << 63, 0, 0)):
            with self.assertRaises((ValueError, TypeError)):
                CacheConfig(*args)
        for args in (("", 0, 0), ("a", -1, 0), ("a", 0, 4), ("a", True, 0),
                     ("\ud800", 0, 0), ("a", 1 << 64, 0)):
            with self.assertRaises((ValueError, TypeError)):
                CacheKey(*args)

    def test_replay_is_exact_and_no_request_history_is_retained(self):
        traces = []
        for _ in range(2):
            cache = WeightCachePolicy(CacheConfig(C, 2 * C, 4 * C))
            trace = []
            for repeat in range(20):
                for name in ("a", "b"):
                    for stage in range(3):
                        trace.append(cache.demand(key(name, stage=stage), 20).to_dict())
                self.assertLessEqual(len(cache.gpu.snapshot()["entries"]), 2)
                self.assertLessEqual(len(cache.ram.snapshot()["entries"]), 4)
            traces.append((trace, cache.snapshot()))
        self.assertEqual(traces[0], traces[1])

    def test_tier_budgets_are_read_only_and_snapshots_are_detached(self):
        tier = TierPolicy(C, C)
        tier.commit(tier.plan(key()), 1, 20)
        for name in ("capacity_bytes", "packet_capacity_bytes"):
            with self.assertRaises(AttributeError):
                setattr(tier, name, 2 * C)
        state = tier.snapshot()
        state["entries"][0]["key"]["matrix_id"] = "changed"
        state["counters"]["admissions"] = 1000
        self.assertTrue(tier.contains(key()))
        self.assertEqual(tier.counters["admissions"], 1)

    def test_hits_update_lru_and_nested_holds_require_balanced_release(self):
        tier = TierPolicy(2 * C, C)
        for seq, name in enumerate(("a", "b", "a"), 1):
            tier.commit(tier.plan(key(name)), seq, 20)
        self.assertEqual(tier.plan(key("c")).evicted, (key("b"),))
        tier.hold(key("b"))
        tier.hold(key("b"))
        tier.release(key("b"))
        self.assertEqual(tier.plan(key("c")).evicted, (key("a"),))
        tier.release(key("b"))
        self.assertEqual(tier.plan(key("c")).evicted, (key("b"),))
        with self.assertRaises(ValueError):
            tier.release(key("b"))


if __name__ == "__main__":
    unittest.main()
