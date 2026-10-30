"""Independent, payload-free oracle for the D-033 demand cache.

This models retention, not scheduling or numerical execution. Callers supply only
packets whose execution dependencies are satisfied. No trace, weights, disk timing
or CUDA objects are retained. Runtime orchestration belongs to the native session.
"""
from __future__ import annotations

from dataclasses import dataclass, field


UINT64_MAX = (1 << 64) - 1


def _uint(value: int, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not minimum <= value <= UINT64_MAX:
        raise ValueError(f"{name} outside uint64 range")


@dataclass(frozen=True, slots=True)
class CacheConfig:
    packet_capacity_bytes: int = 256 * 1024
    gpu_cache_bytes: int = 0
    ram_cache_bytes: int = 0

    def __post_init__(self) -> None:
        for name in ("packet_capacity_bytes", "gpu_cache_bytes", "ram_cache_bytes"):
            _uint(getattr(self, name), name, int(name == "packet_capacity_bytes"))
        cap = self.packet_capacity_bytes
        if cap % 4096 or self.gpu_cache_bytes % cap or self.ram_cache_bytes % cap:
            raise ValueError("packet capacity must be aligned; budgets must be exact slot multiples")
        if 2 * cap + self.gpu_cache_bytes + self.ram_cache_bytes > UINT64_MAX:
            raise ValueError("combined payload reservation overflows uint64")


@dataclass(frozen=True, slots=True)
class CacheKey:
    matrix_id: str
    chunk_index: int
    stage: int

    def __post_init__(self) -> None:
        if not isinstance(self.matrix_id, str) or not self.matrix_id:
            raise ValueError("matrix_id must be a nonempty UTF-8 string")
        self.matrix_id.encode("utf-8", errors="strict")
        _uint(self.chunk_index, "chunk_index")
        _uint(self.stage, "stage")
        if self.stage > 3:
            raise ValueError("stage must be 0..3")

    def sort_key(self) -> tuple[bytes, int, int]:
        return self.matrix_id.encode("utf-8"), self.chunk_index, self.stage

    def to_dict(self) -> dict:
        return {"matrix_id": self.matrix_id, "chunk_index": self.chunk_index, "stage": self.stage}


@dataclass(frozen=True, slots=True)
class Admission:
    key: CacheKey
    reason: str
    slot: int | None
    evicted: tuple[CacheKey, ...]
    _revision: int = field(repr=False)
    _owner: object = field(repr=False)

    def to_dict(self) -> dict:
        return {"key": self.key.to_dict(), "reason": self.reason, "slot": self.slot,
                "evicted": [key.to_dict() for key in self.evicted]}


@dataclass(slots=True)
class _Entry:
    slot: int
    logical_bytes: int
    last_use: int
    held: int = 0


class TierPolicy:
    """One independent tier; plans do not mutate residency or own any payload.

    Commit only after the caller has safely released the victim payload owners.
    Plans are owner/revision-bound and become stale after any mutation, including
    holds and clear. Public snapshots/counters are detached copies.
    """

    def __init__(self, capacity_bytes: int, packet_capacity_bytes: int):
        CacheConfig(packet_capacity_bytes, capacity_bytes, 0)
        self._capacity_bytes = capacity_bytes
        self._packet_capacity_bytes = packet_capacity_bytes
        self._slots = capacity_bytes // packet_capacity_bytes
        self._entries: dict[CacheKey, _Entry] = {}
        self._owner = object()
        self._revision = 0
        self._high_water_bytes = 0
        self._counters = dict(admissions=0, dependency_bypasses=0, capacity_bypasses=0,
                              evictions=0, cascade_victims=0)

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_bytes

    @property
    def packet_capacity_bytes(self) -> int:
        return self._packet_capacity_bytes

    @property
    def counters(self) -> dict:
        return dict(self._counters)

    def contains(self, key: CacheKey) -> bool:
        return key in self._entries

    def validate_packet(self, key: CacheKey, logical_bytes: int) -> None:
        if not isinstance(key, CacheKey):
            raise TypeError("expected CacheKey")
        _uint(logical_bytes, "logical_bytes", 1)
        if logical_bytes > self.packet_capacity_bytes:
            raise ValueError("packet exceeds capacity")
        if key in self._entries and self._entries[key].logical_bytes != logical_bytes:
            raise ValueError("immutable packet length changed")

    def plan(self, key: CacheKey) -> Admission:
        if not isinstance(key, CacheKey):
            raise TypeError("expected CacheKey")

        def decision(reason, slot=None, evicted=()):
            return Admission(key, reason, slot, evicted, self._revision, self._owner)

        if key in self._entries:
            return decision("present", self._entries[key].slot)
        ancestors = {CacheKey(key.matrix_id, key.chunk_index, s) for s in range(key.stage)}
        if not ancestors.issubset(self._entries):
            return decision("dependency")
        victims: tuple[CacheKey, ...] = ()
        if len(self._entries) == self._slots:
            ordered = sorted(self._entries, key=lambda k: (
                int(k.stage == 0), self._entries[k].last_use, *k.sort_key()))
            for candidate in ordered:
                suffix = tuple(sorted((k for k in self._entries if
                    k.matrix_id == candidate.matrix_id and k.chunk_index == candidate.chunk_index
                    and k.stage >= candidate.stage), key=lambda k: -k.stage))
                if all(k not in ancestors and not self._entries[k].held for k in suffix):
                    victims = suffix
                    break
            if not victims:
                return decision("capacity")
        occupied = {e.slot for k, e in self._entries.items() if k not in victims}
        slot = 0
        while slot in occupied:
            slot += 1
        return decision("admit", slot, victims)

    def commit(self, plan: Admission, sequence: int, logical_bytes: int) -> None:
        _uint(sequence, "sequence", 1)
        self.validate_packet(plan.key, logical_bytes)
        if plan._owner is not self._owner or plan != self.plan(plan.key):
            raise ValueError("stale, foreign or altered admission plan")
        if plan.reason == "present":
            self._entries[plan.key].last_use = sequence
        elif plan.reason == "admit":
            for victim in plan.evicted:
                del self._entries[victim]
            self._entries[plan.key] = _Entry(plan.slot, logical_bytes, sequence)
            self._counters["admissions"] += 1
            self._counters["evictions"] += len(plan.evicted)
            self._counters["cascade_victims"] += max(0, len(plan.evicted) - 1)
            self._high_water_bytes = max(self._high_water_bytes,
                                         len(self._entries) * self.packet_capacity_bytes)
        else:
            self._counters[plan.reason + "_bypasses"] += 1
        self._revision += 1

    def hold(self, key: CacheKey) -> None:
        if key not in self._entries:
            raise ValueError("cannot hold a nonresident packet")
        self._entries[key].held += 1
        self._revision += 1

    def release(self, key: CacheKey) -> None:
        if key not in self._entries or not self._entries[key].held:
            raise ValueError("packet has no active hold")
        self._entries[key].held -= 1
        self._revision += 1

    def can_clear(self) -> bool:
        return not any(entry.held for entry in self._entries.values())

    def clear(self) -> None:
        if not self.can_clear():
            raise ValueError("cannot clear a tier with active consumers")
        self._entries.clear()
        self._revision += 1

    def snapshot(self) -> dict:
        return {"reserved_bytes": self.capacity_bytes,
                "occupied_bytes": len(self._entries) * self.packet_capacity_bytes,
                "high_water_bytes": self._high_water_bytes, "counters": self.counters,
                "entries": [dict(key=k.to_dict(), slot=e.slot, logical_bytes=e.logical_bytes,
                                 last_use=e.last_use, held=e.held)
                            for k, e in sorted(self._entries.items(), key=lambda pair: pair[0].sort_key())]}


@dataclass(frozen=True, slots=True)
class DemandDecision:
    sequence: int
    source: str
    ram: Admission | None = None
    gpu: Admission | None = None

    def to_dict(self) -> dict:
        return {"sequence": self.sequence, "source": self.source,
                "ram": self.ram.to_dict() if self.ram else None,
                "gpu": self.gpu.to_dict() if self.gpu else None}


class WeightCachePolicy:
    """Serial successful/failed-load simulator, with no numerical or I/O effects.

    load_succeeded models source validation only, not a partial byte read or CUDA
    compute failure. Actual physical-I/O/discarded-stage accounting belongs to the
    execution harness. Failed demands count a source attempt but never admit.
    """

    def __init__(self, config: CacheConfig):
        self.gpu = TierPolicy(config.gpu_cache_bytes, config.packet_capacity_bytes)
        self.ram = TierPolicy(config.ram_cache_bytes, config.packet_capacity_bytes)
        self._sequence = 0
        self._counters = dict(requests=0, gpu_hits=0, ram_hits=0, ssd_attempts=0,
                              gpu_demand_bytes=0, ram_demand_bytes=0, ssd_demand_bytes=0,
                              h2d_bytes=0, ram_copy_bytes=0)

    @property
    def counters(self) -> dict:
        return dict(self._counters)

    def demand(self, key: CacheKey, logical_bytes: int, *, load_succeeded: bool = True) -> DemandDecision:
        self.gpu.validate_packet(key, logical_bytes)
        self.ram.validate_packet(key, logical_bytes)
        if not isinstance(load_succeeded, bool):
            raise TypeError("load_succeeded must be bool")
        source = "gpu" if self.gpu.contains(key) else "ram" if self.ram.contains(key) else "ssd"
        if source == "gpu" and not load_succeeded:
            raise ValueError("GPU hit has no source load to fail")
        if self._sequence == UINT64_MAX:
            raise OverflowError("demand sequence exhausted")
        self._sequence += 1
        self._counters["requests"] += 1
        self._counters[{"gpu": "gpu_hits", "ram": "ram_hits", "ssd": "ssd_attempts"}[source]] += 1
        self._counters[source + "_demand_bytes"] += logical_bytes
        if not load_succeeded:
            return DemandDecision(self._sequence, source)
        ram = None
        if source != "gpu":
            ram = self.ram.plan(key)
            self.ram.commit(ram, self._sequence, logical_bytes)
            self._counters["h2d_bytes"] += logical_bytes
            if source == "ram":
                self._counters["ram_copy_bytes"] += logical_bytes
        gpu = self.gpu.plan(key)
        self.gpu.commit(gpu, self._sequence, logical_bytes)
        return DemandDecision(self._sequence, source, ram, gpu)

    def clear(self) -> None:
        if not self.gpu.can_clear() or not self.ram.can_clear():
            raise ValueError("cannot clear caches with active consumers")
        self.gpu.clear()
        self.ram.clear()

    def snapshot(self) -> dict:
        return {"sequence": self._sequence, "counters": self.counters,
                "gpu": self.gpu.snapshot(), "ram": self.ram.snapshot()}
