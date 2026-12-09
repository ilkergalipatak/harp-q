"""Hybrid Vertical x Horizontal Progressive LFRU MoE Expert Tiering Manager (G66).

Combines horizontal hot-expert VRAM caching (LFRU decay eviction, inspired by Colibri) with
HARP-Q's vertical progressive ``2+2+2+2`` residual bit-plane hierarchy:

1. **Static-Slab Horizontal Baseline** (``mode="static_slab"``):
   Each expert in VRAM occupies a monolithic ``hot_prefix`` slab. A cache miss MUST stall to
   transfer the entire ``hot_prefix`` slab over PCIe / NVMe.

2. **HARP-Q Vertical x Horizontal Progressive Delta Tiering** (``mode="progressive_delta"``):
   - Every expert keeps its verified ``base_prefix`` (``p1`` 2.125 bpw or ``p2`` 4.125 bpw)
     permanently resident in VRAM so no routing decision can ever stall or crash.
   - The remaining VRAM budget holds a deterministic LFRU cache of ONLY the incremental
     residual delta stages (``base_prefix + 1 .. hot_prefix``, e.g. just ``+2.0 bpw`` ``refine-2``)
     for the hottest experts.
   - Promoting a cold expert transfers ONLY the ``+2.0 bpw`` delta (``2.25x-3.06x`` less PCIe /
     ``O_DIRECT`` bandwidth than a full monolithic slab).
   - Under a per-token latency/I/O budget (``max_sync_promotions_per_token``), misses beyond the
     budget execute immediately from the resident verified ``base_prefix`` (zero stall!) while
     queuing async background delta promotion for subsequent tokens.
   - Optional delta integrity failure (corrupted CRC32C / SHA-256) cleanly falls back to the
     verified resident ``base_prefix`` without crashing (HARP-Q invariant).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable


ExpertKey = tuple[int, int]  # (layer_idx, expert_idx)


@dataclass(frozen=True)
class ExpertStageSizes:
    """Exact byte sizes of progressive stages for one MoE expert."""

    base_bytes: int        # Resident floor (e.g. p1 or p2)
    delta_bytes: int       # Incremental residual delta to reach hot_prefix (e.g. refine-2)
    full_hot_bytes: int    # Full monolithic hot slab (base_bytes + delta_bytes)

    def __post_init__(self) -> None:
        if self.base_bytes <= 0 or self.delta_bytes < 0 or self.full_hot_bytes < self.base_bytes:
            raise ValueError("invalid expert stage byte sizes")
        if self.base_bytes + self.delta_bytes != self.full_hot_bytes:
            raise ValueError("full_hot_bytes must equal base_bytes + delta_bytes")


@dataclass(frozen=True)
class RoutingDecision:
    """Deterministic outcome for one routed expert activation."""

    expert: ExpertKey
    served_prefix: int
    cache_hit: bool
    stalled: bool
    deadline_fallback: bool
    integrity_fallback: bool
    bytes_transferred: int
    promoted: bool
    evicted: ExpertKey | None = None


@dataclass
class TierTelemetry:
    """Cumulative deterministic telemetry across a routing trace."""

    total_activations: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    sync_stalls: int = 0
    deadline_fallbacks: int = 0
    integrity_fallbacks: int = 0
    promotions: int = 0
    evictions: int = 0
    bytes_transferred: int = 0
    prefix_counts: dict[int, int] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / max(1, self.total_activations)

    @property
    def stall_rate(self) -> float:
        return self.sync_stalls / max(1, self.total_activations)

    @property
    def mean_served_prefix(self) -> float:
        if not self.total_activations:
            return 0.0
        return sum(p * c for p, c in self.prefix_counts.items()) / self.total_activations

    def to_dict(self) -> dict:
        return {
            "total_activations": self.total_activations,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": round(self.hit_rate, 6),
            "sync_stalls": self.sync_stalls,
            "stall_rate": round(self.stall_rate, 6),
            "deadline_fallbacks": self.deadline_fallbacks,
            "integrity_fallbacks": self.integrity_fallbacks,
            "promotions": self.promotions,
            "evictions": self.evictions,
            "bytes_transferred": self.bytes_transferred,
            "bytes_per_activation": round(self.bytes_transferred / max(1, self.total_activations), 2),
            "prefix_counts": {str(k): v for k, v in sorted(self.prefix_counts.items())},
            "mean_served_prefix": round(self.mean_served_prefix, 4),
        }


class ProgressiveMoeTierManager:
    """Deterministic LFRU VRAM tiering controller for static-slab vs progressive-delta MoE."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_experts_per_layer: int,
        sizes: ExpertStageSizes,
        vram_budget_bytes: int,
        mode: str = "progressive_delta",
        base_prefix: int = 2,
        hot_prefix: int = 3,
        lfru_decay: float = 0.995,
        decay_interval: int = 64,
        min_hits_to_promote: int = 1,
        max_sync_promotions_per_token: int | None = None,
        allow_deadline_fallback: bool = True,
    ) -> None:
        if mode not in ("progressive_delta", "static_slab"):
            raise ValueError(f"unsupported mode: {mode}")
        if not (1 <= base_prefix <= hot_prefix <= 4):
            raise ValueError("prefixes must satisfy 1 <= base_prefix <= hot_prefix <= 4")
        if num_layers <= 0 or num_experts_per_layer <= 0:
            raise ValueError("num_layers and num_experts_per_layer must be positive")
        if vram_budget_bytes <= 0:
            raise ValueError("vram_budget_bytes must be positive")
        if not (0.0 < lfru_decay <= 1.0):
            raise ValueError("lfru_decay must lie in (0, 1]")

        self.num_layers = num_layers
        self.num_experts_per_layer = num_experts_per_layer
        self.total_experts = num_layers * num_experts_per_layer
        self.sizes = sizes
        self.vram_budget_bytes = vram_budget_bytes
        self.mode = mode
        self.base_prefix = base_prefix
        self.hot_prefix = hot_prefix
        self.lfru_decay = lfru_decay
        self.decay_interval = max(1, int(decay_interval))
        self.min_hits_to_promote = max(1, int(min_hits_to_promote))
        self.max_sync_promotions_per_token = max_sync_promotions_per_token
        self.allow_deadline_fallback = allow_deadline_fallback

        if mode == "progressive_delta":
            self.resident_base_bytes = self.total_experts * sizes.base_bytes
            if vram_budget_bytes < self.resident_base_bytes:
                raise ValueError(
                    f"vram_budget_bytes ({vram_budget_bytes}) is smaller than required resident "
                    f"base_prefix floor ({self.resident_base_bytes}); lower base_prefix to p1"
                )
            self.delta_pool_bytes = vram_budget_bytes - self.resident_base_bytes
            self.slot_bytes = sizes.delta_bytes
            self.max_hot_slots = (
                self.total_experts
                if sizes.delta_bytes == 0
                else min(self.total_experts, self.delta_pool_bytes // sizes.delta_bytes)
            )
        else:
            # Horizontal static-slab LFRU (Colibri-style): entire hot slab per cached slot; no base floor.
            self.resident_base_bytes = 0
            self.delta_pool_bytes = vram_budget_bytes
            self.slot_bytes = sizes.full_hot_bytes
            self.max_hot_slots = min(self.total_experts, vram_budget_bytes // sizes.full_hot_bytes)

        self._step = 0
        self._resident_hot: set[ExpertKey] = set()
        self._freq: dict[ExpertKey, float] = {}
        self._last_touch: dict[ExpertKey, int] = {}
        self._raw_hits: dict[ExpertKey, int] = {}
        self._pending_async: list[ExpertKey] = []
        self.telemetry = TierTelemetry()

    @property
    def resident_hot_count(self) -> int:
        return len(self._resident_hot)

    @property
    def vram_used_bytes(self) -> int:
        return self.resident_base_bytes + len(self._resident_hot) * self.slot_bytes

    def is_hot(self, expert: ExpertKey) -> bool:
        return expert in self._resident_hot

    def resident_prefix(self, expert: ExpertKey) -> int:
        if expert in self._resident_hot:
            return self.hot_prefix
        return self.base_prefix if self.mode == "progressive_delta" else 0

    def _lfru_score(self, expert: ExpertKey) -> tuple[float, int, ExpertKey]:
        # Deterministic total order: lowest (decayed_freq, last_touch, expert_key) is evicted first.
        return (self._freq.get(expert, 0.0), self._last_touch.get(expert, -1), expert)

    def _maybe_decay(self) -> None:
        if self._step > 0 and (self._step % self.decay_interval == 0):
            d = self.lfru_decay
            for k in list(self._freq.keys()):
                self._freq[k] *= d

    def _select_victim(self, protected: set[ExpertKey]) -> ExpertKey | None:
        candidates = [e for e in self._resident_hot if e not in protected]
        if not candidates:
            return None
        return min(candidates, key=self._lfru_score)

    def _promote_locked(
        self,
        expert: ExpertKey,
        protected: set[ExpertKey],
        verify_delta_fn: Callable[[ExpertKey], bool] | None = None,
    ) -> tuple[bool, bool, ExpertKey | None]:
        """Attempt to insert *expert* into hot VRAM pool. Returns (promoted, integrity_failed, evicted)."""
        if expert in self._resident_hot:
            return False, False, None
        if self.max_hot_slots <= 0:
            return False, False, None

        if verify_delta_fn is not None and not verify_delta_fn(expert):
            return False, True, None

        evicted: ExpertKey | None = None
        if len(self._resident_hot) >= self.max_hot_slots:
            victim = self._select_victim(protected)
            if victim is None:
                return False, False, None
            # In progressive_delta mode, cold misses already execute on-GPU from resident base_prefix,
            # so never thrash a hotter resident expert for a colder one-hit-wonder!
            if self.mode == "progressive_delta" and self._lfru_score(expert) <= self._lfru_score(victim):
                return False, False, None
            self._resident_hot.remove(victim)
            self.telemetry.evictions += 1
            evicted = victim

        self._resident_hot.add(expert)
        self.telemetry.promotions += 1
        self.telemetry.bytes_transferred += self.slot_bytes
        return True, False, evicted

    def flush_async_promotions(
        self,
        *,
        max_count: int | None = None,
        verify_delta_fn: Callable[[ExpertKey], bool] | None = None,
    ) -> int:
        """Apply queued background delta promotions between tokens (non-stalling prefetch path)."""
        if self.mode != "progressive_delta" or not self._pending_async:
            return 0
        applied = 0
        # Deduplicate while preserving deterministic priority (highest LFRU score first).
        seen: set[ExpertKey] = set()
        unique: list[ExpertKey] = []
        for e in self._pending_async:
            if e not in seen and e not in self._resident_hot:
                seen.add(e)
                unique.append(e)
        unique.sort(key=self._lfru_score, reverse=True)
        self._pending_async.clear()

        for expert in unique:
            if max_count is not None and applied >= max_count:
                self._pending_async.append(expert)
                continue
            promoted, integrity_failed, _ = self._promote_locked(expert, set(), verify_delta_fn)
            if integrity_failed:
                self.telemetry.integrity_fallbacks += 1
            elif promoted:
                applied += 1
        return applied

    def route_token(
        self,
        routed_experts: Iterable[ExpertKey],
        *,
        verify_delta_fn: Callable[[ExpertKey], bool] | None = None,
    ) -> list[RoutingDecision]:
        """Process all routed experts for one decode token deterministically."""
        experts = list(routed_experts)
        protected = set(experts)
        decisions: list[RoutingDecision] = []
        sync_promos_used = 0

        for expert in experts:
            self._step += 1
            self._maybe_decay()
            self._freq[expert] = self._freq.get(expert, 0.0) + 1.0
            self._last_touch[expert] = self._step
            self._raw_hits[expert] = self._raw_hits.get(expert, 0) + 1
            self.telemetry.total_activations += 1

            if expert in self._resident_hot:
                self.telemetry.cache_hits += 1
                self.telemetry.prefix_counts[self.hot_prefix] = (
                    self.telemetry.prefix_counts.get(self.hot_prefix, 0) + 1
                )
                decisions.append(
                    RoutingDecision(
                        expert=expert,
                        served_prefix=self.hot_prefix,
                        cache_hit=True,
                        stalled=False,
                        deadline_fallback=False,
                        integrity_fallback=False,
                        bytes_transferred=0,
                        promoted=False,
                    )
                )
                continue

            # Cache miss!
            self.telemetry.cache_misses += 1

            if self.mode == "static_slab":
                # Colibri-style horizontal static slab: MUST stall to fetch the entire slab!
                self.telemetry.sync_stalls += 1
                promoted, integrity_failed, evicted = self._promote_locked(
                    expert, protected, verify_delta_fn
                )
                if integrity_failed:
                    raise RuntimeError(
                        f"static_slab mode cannot recover from corrupted slab on expert {expert}"
                    )
                bytes_tx = self.slot_bytes if promoted else self.sizes.full_hot_bytes
                if not promoted:
                    # Even if cache has 0 slots, must stream the slab over PCIe to execute.
                    self.telemetry.bytes_transferred += self.sizes.full_hot_bytes
                self.telemetry.prefix_counts[self.hot_prefix] = (
                    self.telemetry.prefix_counts.get(self.hot_prefix, 0) + 1
                )
                decisions.append(
                    RoutingDecision(
                        expert=expert,
                        served_prefix=self.hot_prefix,
                        cache_hit=False,
                        stalled=True,
                        deadline_fallback=False,
                        integrity_fallback=False,
                        bytes_transferred=bytes_tx,
                        promoted=promoted,
                        evicted=evicted,
                    )
                )
                continue

            # HARP-Q Vertical x Horizontal Progressive Delta mode!
            within_sync_budget = (
                self.max_sync_promotions_per_token is None
                or sync_promos_used < self.max_sync_promotions_per_token
            )
            hot_enough = self._raw_hits[expert] >= self.min_hits_to_promote

            if self.max_hot_slots > 0 and hot_enough and within_sync_budget and not (
                self.allow_deadline_fallback and self.max_sync_promotions_per_token == 0
            ):
                promoted, integrity_failed, evicted = self._promote_locked(
                    expert, protected, verify_delta_fn
                )
                if integrity_failed:
                    # HARP-Q invariant: corrupted optional delta falls back cleanly to verified base_prefix!
                    self.telemetry.integrity_fallbacks += 1
                    self.telemetry.prefix_counts[self.base_prefix] = (
                        self.telemetry.prefix_counts.get(self.base_prefix, 0) + 1
                    )
                    decisions.append(
                        RoutingDecision(
                            expert=expert,
                            served_prefix=self.base_prefix,
                            cache_hit=False,
                            stalled=False,
                            deadline_fallback=False,
                            integrity_fallback=True,
                            bytes_transferred=0,
                            promoted=False,
                        )
                    )
                    continue
                if promoted:
                    sync_promos_used += 1
                    self.telemetry.sync_stalls += 1
                    self.telemetry.prefix_counts[self.hot_prefix] = (
                        self.telemetry.prefix_counts.get(self.hot_prefix, 0) + 1
                    )
                    decisions.append(
                        RoutingDecision(
                            expert=expert,
                            served_prefix=self.hot_prefix,
                            cache_hit=False,
                            stalled=True,
                            deadline_fallback=False,
                            integrity_fallback=False,
                            bytes_transferred=self.slot_bytes,
                            promoted=True,
                            evicted=evicted,
                        )
                    )
                    continue

            # Zero-stall deadline fallback: execute immediately from resident verified base_prefix
            # and queue delta promotion asynchronously for future tokens!
            self.telemetry.deadline_fallbacks += 1
            if self.max_hot_slots > 0 and hot_enough:
                self._pending_async.append(expert)
            self.telemetry.prefix_counts[self.base_prefix] = (
                self.telemetry.prefix_counts.get(self.base_prefix, 0) + 1
            )
            decisions.append(
                RoutingDecision(
                    expert=expert,
                    served_prefix=self.base_prefix,
                    cache_hit=False,
                    stalled=False,
                    deadline_fallback=True,
                    integrity_fallback=False,
                    bytes_transferred=0,
                    promoted=False,
                )
            )

        return decisions
