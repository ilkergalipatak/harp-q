#!/usr/bin/env python3
"""NumPy/serial parity, independent traffic accounting and persistent-session failures."""
import argparse
import errno
import json
import os
import random
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_native_chunks import fixture, corrupt_chunk, ChunkedContainerReader, progressive_matmul
from harpq.weight_cache import CacheKey, TierPolicy


def empty_counts():
    return dict(requests=0, ssd_attempts=0, gpu_hits=0, ram_hits=0, physical=0, logical=0,
                h2d=0, applied=0, computed=0, discarded=0, wasted_physical=0,
                wasted_logical=0, wasted_h2d=0, ram_copy=0, gpu_bytes=0, ram_bytes=0)


def demand(name, sample, prefix=4, **changes):
    return dict(matrix=name, prefix=prefix, **sample) | changes


def check_success(op, response, matrices, reader, totals, failure=None):
    assert "error" not in response and not response["poisoned"], response
    if op.get("op") == "clear":
        assert response["clear"] and response["total"] == totals
        return
    name, prefix = op["matrix"], op["prefix"]
    layout = reader.layouts[name]
    available = next((s for s in range(prefix) if not all(
        reader.available(name, s, c.index) for c in layout.chunks())), prefix)
    failed = failure is not None and name == failure[0] and failure[1] < available
    effective = failure[1] if failed else available
    result = response["result"]
    expected = progressive_matmul(op["input"], matrices[name], prefix=effective, bias=op.get("bias") or None)
    np.testing.assert_allclose(result["output"], expected, atol=2e-4, rtol=2e-4)
    assert result["prefix"] == effective and result["stop"] == (2 if failed else 1 if available < prefix else 0)
    records = [r for r in reader.records if r.metadata["matrix_id"] == name and r.stage < effective]
    discarded = sorted([r for r in reader.records if failed and r.metadata["matrix_id"] == name
                        and r.stage == effective and r.metadata["chunk_index"] <= failure[2]],
                       key=lambda r: r.metadata["chunk_index"])
    logical = sum(r.length for r in records)
    wasted_logical = sum(r.length for r in discarded)
    wasted_h2d = sum(r.length for r in discarded[:-1])
    physical = lambda entries: sum((r.length + 4095) // 4096 * 4096 for r in entries)
    counts = empty_counts() | dict(requests=len(records) + len(discarded),
        ssd_attempts=len(records) + len(discarded), physical=physical(records + discarded),
        logical=logical + wasted_logical, h2d=logical + wasted_h2d, applied=logical,
        computed=len(records) + (failure[2] if failed else 0), discarded=failure[2] if failed else 0,
        wasted_physical=physical(discarded), wasted_logical=wasted_logical, wasted_h2d=wasted_h2d)
    assert response["call"] == counts, (response["call"], counts)
    for key, value in counts.items():
        totals[key] += value
    assert response["total"] == totals, (response["total"], totals)
    assert response["memory"]["vectors"] >= (layout.original_shape[1] + 2 * layout.original_shape[0] + 128) * 4
    assert response["memory"]["metadata"] == len(reader.manifest["packs"])


def check_gpu(operations, responses, matrices, reader, budget, failure=None, capacity=8192, ram_budget=0,
              failure_bytes=None):
    """Independent per-packet policy oracle plus numerical/physical-work accounting."""
    policy = TierPolicy(budget, capacity)
    ram = TierPolicy(ram_budget, capacity)
    totals = empty_counts()
    sequence = 0
    for op, response in zip(operations, responses):
        action = op.get("op", "run")
        if action == "clear":
            if not policy.can_clear() or not ram.can_clear():
                assert "error" in response and not response["poisoned"]
            else:
                policy.clear()
                ram.clear()
                assert response["clear"]
        elif action in ("hold", "release"):
            tier = ram if op.get("tier") == "ram" else policy
            for entry in tier.snapshot()["entries"]:
                getattr(tier, action)(CacheKey(**entry["key"]))
        else:
            assert "error" not in response and not response["poisoned"], response
            before = policy.counters
            ram_before = ram.counters
            counts = empty_counts()
            effective, stop = 0, 0
            for stage in range(op["prefix"]):
                if not all(reader.available(op["matrix"], stage, c.index) for c in reader.layouts[op["matrix"]].chunks()):
                    stop = 1
                    break
                stage_counts = counts.copy()
                stage_applied = 0
                packets = sorted((r for r in reader.records if r.metadata["matrix_id"] == op["matrix"] and r.stage == stage),
                                 key=lambda r: r.metadata["chunk_index"])
                for packet in packets:
                    key = CacheKey(op["matrix"], packet.metadata["chunk_index"], stage)
                    sequence += 1
                    counts["requests"] += 1
                    hit = policy.contains(key)
                    if hit:
                        counts["gpu_hits"] += 1
                        counts["gpu_bytes"] += packet.length
                    else:
                        if ram.contains(key):
                            counts["ram_hits"] += 1
                            counts["ram_bytes"] += packet.length
                            counts["ram_copy"] += packet.length
                        else:
                            failed = failure == (key.matrix_id, stage, key.chunk_index) and (
                                failure_bytes is None or op.get("io_failure", False))
                            completed = failure_bytes if failed and failure_bytes is not None else (packet.length + 4095) // 4096 * 4096
                            counts["ssd_attempts"] += 1
                            counts["physical"] += completed
                            counts["logical"] += min(completed, packet.length)
                            if failed:
                                stop = 2
                                break
                        if ram_budget:
                            ram.commit(ram.plan(key), sequence, packet.length)
                        counts["h2d"] += packet.length
                    if budget:
                        plan = policy.plan(key)
                        policy.commit(plan, sequence, packet.length)
                    counts["computed"] += 1
                    stage_applied += packet.length
                if stop:
                    for waste, work in (("discarded", "computed"), ("wasted_physical", "physical"),
                                        ("wasted_logical", "logical"), ("wasted_h2d", "h2d")):
                        counts[waste] += counts[work] - stage_counts[work]
                    break
                effective += 1
                counts["applied"] += stage_applied
            np.testing.assert_allclose(response["result"]["output"], progressive_matmul(
                op["input"], matrices[op["matrix"]], prefix=effective, bias=op.get("bias") or None), atol=2e-4, rtol=2e-4)
            assert (response["result"]["prefix"], response["result"]["stop"]) == (effective, stop)
            assert response["call"] == counts, (op, response["call"], counts)
            assert response["actual_weight_h2d"] == counts["h2d"]
            assert response["gpu_call"] == {k: v - before[k] for k, v in policy.counters.items()}
            assert response["ram_call"] == {k: v - ram_before[k] for k, v in ram.counters.items()}
            for key, value in counts.items():
                totals[key] += value
        assert response["total"] == totals, (response["total"], totals)
        assert response["gpu_total"] == policy.counters
        snapshot = policy.snapshot()
        assert response["memory"]["gpu_reserved"] == budget
        assert response["memory"]["gpu_occupied"] == snapshot["occupied_bytes"]
        assert response["memory"]["gpu_peak"] == snapshot["high_water_bytes"]
        assert response["resident"] == [dict(matrix=e["key"]["matrix_id"], chunk=e["key"]["chunk_index"],
            stage=e["key"]["stage"], slot=e["slot"], last_use=e["last_use"], held=e["held"]) for e in snapshot["entries"]]
        assert response["ram_total"] == ram.counters
        snapshot = ram.snapshot()
        assert response["memory"]["ram_reserved"] == ram_budget
        assert response["memory"]["ram_occupied"] == snapshot["occupied_bytes"]
        assert response["memory"]["ram_peak"] == snapshot["high_water_bytes"]
        assert response["ram_resident"] == [dict(matrix=e["key"]["matrix_id"], chunk=e["key"]["chunk_index"],
            stage=e["key"]["stage"], slot=e["slot"], last_use=e["last_use"], held=e["held"]) for e in snapshot["entries"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--expected-validation", choices=("owning", "borrowed"), default="owning")
    args = parser.parse_args()
    cases = calls = 0
    with tempfile.TemporaryDirectory(prefix="harpq-cache-gemv-",
                                     dir=os.environ.get("HARPQ_DIRECT_IO_TEST_DIR")) as directory:
        root = Path(directory)

        def invoke(path, operations, **config):
            nonlocal cases, calls
            process = subprocess.run([str(args.probe.resolve()), str(path), "--gemv"],
                input=json.dumps(dict(operations=operations, **config)), text=True,
                capture_output=True, timeout=60)
            assert process.returncode == 0, (path.name, process.stdout, process.stderr)
            responses = json.loads(process.stdout)
            assert len(responses) == len(operations)
            for response in responses:
                assert response["cached_validation"] == args.expected_validation
                if args.expected_validation == "borrowed":
                    assert response["memory"]["validation"] == 0
                assert response["memory"]["host"] == response["memory"]["streaming"] == config.get("capacity", 8192)
                reports = [(response["total"], response["total_ratios"])]
                if "call" in response:
                    reports.append((response["call"], response["call_ratios"]))
                for counts, ratios in reports:
                    for label, denominator in (("physical_per_read_logical", "logical"),
                                               ("physical_per_committed_logical", "applied")):
                        expected = counts["physical"] / counts[denominator] if counts[denominator] else None
                        assert ratios[label] == expected, (ratios, counts)
            cases += 1
            calls += len(operations)
            return responses

        for label, options in (("valid", {}), ("wide", dict(shapes=[("wide", (129, 2049))], cap=65536, group=128)),
                               ("scale-dense", dict(shapes=[("tiny", (5, 9))], cap=65536, group=1))):
            path = root / label
            matrices, samples = fixture(path, **options)
            operations = []
            for repeat in range(2):
                operations.append(dict(op="clear"))
                for prefix in range(1, 5):
                    for name, sample in samples.items():
                        operations.append(demand(name, sample, prefix,
                            input=(np.asarray(sample["input"]) * (1 if repeat == 0 else -0.75)).tolist(),
                            bias=sample["bias"] if repeat == 0 else [], no_new_packet=True))
            responses = invoke(path, operations, capacity=options.get("cap", 8192))
            with ChunkedContainerReader(path) as reader:
                totals = empty_counts()
                for op, response in zip(operations, responses):
                    check_success(op, response, matrices, reader, totals)

        path = root / "ram-fitting"
        matrices, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        operations = [demand(name, sample, prefix, no_new_packet=True) for prefix in (4, 1, 2, 3, 4)]
        with ChunkedContainerReader(path) as reader:
            records = [r for r in reader.records if r.metadata["matrix_id"] == name]
            responses = invoke(path, operations, ram_budget=len(records) * 8192)
            for i, (op, response) in enumerate(zip(operations, responses)):
                assert "error" not in response and not response["poisoned"], response
                packets = [r for r in records if r.stage < op["prefix"]]
                logical = sum(r.length for r in packets)
                assert response["call"]["h2d"] == response["actual_weight_h2d"] == logical
                assert response["call"]["ram_hits"] == (len(packets) if i else 0)
                assert response["call"]["ram_copy"] == (logical if i else 0)
                assert response["call"]["ssd_attempts"] == (0 if i else len(packets))
                if i:
                    assert response["call"]["physical"] == response["call"]["logical"] == 0
                np.testing.assert_allclose(response["result"]["output"], progressive_matmul(
                    op["input"], matrices[name], prefix=op["prefix"], bias=op["bias"]), atol=2e-4, rtol=2e-4)

        path = root / "gpu-fitting"
        matrices, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        operations = [demand(name, sample, prefix, no_new_packet=True) for prefix in (4, 1, 2, 3, 4)]
        with ChunkedContainerReader(path) as reader:
            records = [r for r in reader.records if r.metadata["matrix_id"] == name]
            budget = len(records) * 8192
            responses = invoke(path, operations, gpu_budget=budget)
            totals = empty_counts()
            for i, (op, response) in enumerate(zip(operations, responses)):
                assert "error" not in response and not response["poisoned"], response
                packets = [r for r in records if r.stage < op["prefix"]]
                logical = sum(r.length for r in packets)
                counts = empty_counts() | dict(requests=len(packets), computed=len(packets), applied=logical)
                if i == 0:
                    counts.update(ssd_attempts=len(packets), logical=logical, h2d=logical,
                                  physical=sum((r.length + 4095) // 4096 * 4096 for r in packets))
                else:
                    counts.update(gpu_hits=len(packets), gpu_bytes=logical)
                assert response["call"] == counts, (response["call"], counts)
                for key, value in counts.items():
                    totals[key] += value
                assert response["total"] == totals
                assert response["memory"]["gpu_occupied"] == response["memory"]["gpu_peak"] == budget
                assert response["gpu_total"] == dict(admissions=len(records), evictions=0,
                    cascade_victims=0, dependency_bypasses=0, capacity_bypasses=0)
                np.testing.assert_allclose(response["result"]["output"], progressive_matmul(
                    op["input"], matrices[name], prefix=op["prefix"], bias=op["bias"]), atol=2e-4, rtol=2e-4)

        # Delay default-stream stage initialization: nonblocking compute must not
        # consume the candidate until its seed (and earlier input/bias) is ready.
        path = root / "stage-seed-order"
        matrices, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        for gpu_slots, ram_slots in ((0, 0), (32, 0), (0, 32), (1, 32)):
            operations = [demand(name, sample)]
            operations += [demand(name, sample, p, delay_stage_seed=True,
                           bias=sample["bias"] if p % 2 else []) for p in (1, 2, 3, 4)]
            responses = invoke(path, operations, gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
            with ChunkedContainerReader(path) as reader:
                check_gpu(operations, responses, matrices, reader, gpu_slots * 8192, ram_budget=ram_slots * 8192)

        path = root / "gpu-pressure"
        matrices, samples = fixture(path)
        operations = []
        for repeat in range(3):
            operations.append(dict(op="clear"))
            for prefix in (4, 1, 3, 2, 4, 4):
                for matrix, sample in samples.items():
                    operations.append(demand(matrix, sample, prefix, no_new_packet=True,
                        input=(np.asarray(sample["input"]) * (repeat - 0.75)).tolist(),
                        bias=sample["bias"] if repeat % 2 == 0 else []))
        for slots in (1, 3, 6, 7, 8, 12, 24, 32):
            budget = slots * 8192
            responses = invoke(path, operations, gpu_budget=budget)
            with ChunkedContainerReader(path) as reader:
                check_gpu(operations, responses, matrices, reader, budget)
            if slots == 24:
                assert responses[-1]["gpu_total"]["cascade_victims"] > 0

        # Same deterministic trace through two independently closed tiers, including
        # RAM-only, oversized working sets and both directions of asymmetric budgets.
        for gpu_slots, ram_slots in ((0, 1), (0, 3), (0, 7), (0, 24), (1, 1), (1, 24),
                                     (6, 3), (7, 24), (24, 1), (24, 24)):
            responses = invoke(path, operations, gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
            with ChunkedContainerReader(path) as reader:
                check_gpu(operations, responses, matrices, reader, gpu_slots * 8192, ram_budget=ram_slots * 8192)
            if (gpu_slots, ram_slots) == (7, 24):
                replay = invoke(path, operations, gpu_budget=7 * 8192, ram_budget=24 * 8192)
                assert replay == responses

        first, second = list(samples)
        for tier in ("gpu", "ram"):
            held = [demand(first, samples[first], 1), dict(op="hold", tier=tier), dict(op="clear"),
                    demand(second, samples[second]), dict(op="release", tier=tier), dict(op="clear"),
                    demand(first, samples[first])]
            responses = invoke(path, held, gpu_budget=6 * 8192, ram_budget=6 * 8192)
            with ChunkedContainerReader(path) as reader:
                check_gpu(held, responses, matrices, reader, 6 * 8192, ram_budget=6 * 8192)
            assert responses[2]["resident"] == responses[1]["resident"]
            assert responses[2]["ram_resident"] == responses[1]["ram_resident"]
            assert responses[3][tier + "_call"]["capacity_bypasses"] > 0

        for tier in ("gpu", "ram"):
            clear_fault = [demand(first, samples[first]), dict(op="clear", exhaust_revision=tier),
                           demand(first, samples[first]), dict(op="clear"), demand(first, samples[first])]
            responses = invoke(path, clear_fault, gpu_budget=8192, ram_budget=24 * 8192)
            assert "counter overflow" in responses[1]["error"] and not responses[1]["poisoned"]
            for field in ("total", "gpu_total", "ram_total", "resident", "ram_resident", "memory"):
                assert responses[0][field] == responses[1][field]
            assert responses[2]["call"]["ssd_attempts"] == 0
            assert responses[4]["call"]["ssd_attempts"] == 24

        # Promotion must wait for the previous GPU consumer, just like disk uploads.
        promoted = [demand(first, samples[first], 1),
                    demand(first, samples[first], 1, queued_eviction=True, no_new_packet=True)]
        responses = invoke(path, promoted, gpu_budget=8192, ram_budget=6 * 8192)
        with ChunkedContainerReader(path) as reader:
            check_gpu(promoted, responses, matrices, reader, 8192, ram_budget=6 * 8192)
        assert responses[1]["guarded_evictions"] == responses[1]["call"]["ram_hits"] == 6

        # Active leases protect every victim; streaming must still execute at the requested prefix.
        first, second = list(samples)
        operations = [demand(first, samples[first], 1), dict(op="hold"), dict(op="clear"),
                      demand(second, samples[second]), dict(op="release"),
                      demand(second, samples[second]), dict(op="clear"), demand(first, samples[first])]
        responses = invoke(path, operations, gpu_budget=8192)
        with ChunkedContainerReader(path) as reader:
            check_gpu(operations, responses, matrices, reader, 8192)
        assert responses[3]["gpu_call"]["capacity_bypasses"] > 0

        operations = [demand(first, samples[first], 1), demand(second, samples[second], 1,
                      queued_eviction=True, no_new_packet=True)]
        responses = invoke(path, operations, gpu_budget=8192)
        with ChunkedContainerReader(path) as reader:
            check_gpu(operations, responses, matrices, reader, 8192)
        assert responses[1]["guarded_evictions"] == 2

        # Different codec geometry and large chunks must also reuse packed GPU bytes.
        for label, shape, group in (("wide", (129, 2049), 128), ("scales", (5, 9), 1)):
            path = root / ("gpu-" + label)
            matrices, samples = fixture(path, shapes=[(label, shape)], cap=65536, group=group)
            operations = [demand(label, samples[label], p, no_new_packet=True) for p in (4, 1, 4, 2, 3, 4)]
            responses = invoke(path, operations, capacity=65536, gpu_budget=32 * 65536)
            with ChunkedContainerReader(path) as reader:
                check_gpu(operations, responses, matrices, reader, 32 * 65536, capacity=65536)
            for gpu_slots in (0, 1):
                responses = invoke(path, operations, capacity=65536, gpu_budget=gpu_slots * 65536, ram_budget=32 * 65536)
                with ChunkedContainerReader(path) as reader:
                    check_gpu(operations, responses, matrices, reader, gpu_slots * 65536,
                              capacity=65536, ram_budget=32 * 65536)

        for codec in (False, True):
            for stage in (1, 2, 3):
                for chunk in (0, 3, 5):
                    path = root / f"gpu-optional-{codec}-{stage}-{chunk}"
                    matrices, samples = fixture(path)
                    name = next(iter(samples))
                    corrupt_chunk(path, name, stage, chunk, codec=codec)
                    operations = [demand(name, samples[name], p) for p in (1, 2, 3, 4, 4)]
                    operations += [dict(op="clear"), operations[-1]]
                    responses = invoke(path, operations, gpu_budget=32 * 8192)
                    with ChunkedContainerReader(path) as reader:
                        check_gpu(operations, responses, matrices, reader, 32 * 8192, (name, stage, chunk))
                    assert responses[4]["call"]["ssd_attempts"] == 1  # Retry only the failing packet.
                    for gpu_slots in (0, 6):
                        responses = invoke(path, operations, gpu_budget=gpu_slots * 8192, ram_budget=32 * 8192)
                        with ChunkedContainerReader(path) as reader:
                            check_gpu(operations, responses, matrices, reader, gpu_slots * 8192,
                                      (name, stage, chunk), ram_budget=32 * 8192)
                        assert responses[4]["call"]["ssd_attempts"] == 1

        for stage in (1, 3):
            path = root / f"gpu-missing-{stage}"
            matrices, samples = fixture(path)
            name = next(iter(samples))
            with ChunkedContainerReader(path) as reader:
                missing = next(r.pack_name for r in reader.records if r.stage == stage)
            (path / missing).unlink()  # This test's disposable optional-pack fixture.
            operations = [demand(name, samples[name], p) for p in (4, 1, 2, 3, 4)]
            responses = invoke(path, operations, gpu_budget=32 * 8192)
            with ChunkedContainerReader(path) as reader:
                check_gpu(operations, responses, matrices, reader, 32 * 8192)
            assert responses[-1]["call"]["ssd_attempts"] == responses[-1]["call"]["h2d"] == 0
            responses = invoke(path, operations, ram_budget=32 * 8192)
            with ChunkedContainerReader(path) as reader:
                check_gpu(operations, responses, matrices, reader, 0, ram_budget=32 * 8192)
            assert responses[-1]["call"]["ssd_attempts"] == 0

        # Cached RAM is an internal trust boundary: CRC or codec damage is fatal,
        # even in optional stages. No disk fallback, no partial output, no reuse.
        for codec in ("crc", "codec"):
            for stage, chunk in ((0, 0), (1, 3), (3, 5)):
                path = root / f"ram-corrupt-{codec}-{stage}-{chunk}"
                matrices, samples = fixture(path)
                name, sample = next(iter(samples.items()))
                good = demand(name, sample, control=False)
                operations = [good, good | dict(corrupt_ram=codec, corrupt_stage=stage, corrupt_chunk=chunk),
                              good, dict(op="clear")]
                responses = invoke(path, operations, ram_budget=32 * 8192)
                initial, broken = responses[:2]
                assert "error" not in initial and "error" in broken and broken["poisoned"]
                assert "CRC" in broken["error"] if codec == "crc" else "magic" in broken["error"]
                with ChunkedContainerReader(path) as reader:
                    preceding = [r for r in reader.records if r.metadata["matrix_id"] == name and
                        (r.stage < stage or r.stage == stage and r.metadata["chunk_index"] < chunk)]
                    copied = sum(r.length for r in preceding)
                    bad_packet = next(r for r in reader.records if r.metadata["matrix_id"] == name and
                                      r.stage == stage and r.metadata["chunk_index"] == chunk)
                for key in ("physical", "logical", "ssd_attempts"):
                    assert broken["total"][key] == initial["total"][key]
                assert broken["total"]["ram_hits"] == len(preceding) + 1
                assert broken["total"]["ram_bytes"] == copied + bad_packet.length
                assert broken["total"]["ram_copy"] == copied
                assert broken["total"]["h2d"] - initial["total"]["h2d"] == copied
                assert broken["actual_weight_h2d"] == copied
                for response in responses[2:]:
                    assert "poisoned" in response["error"] and response["total"] == broken["total"]

        # GPU source wins without touching a duplicate RAM entry (no hidden demotion).
        path = root / "gpu-before-ram"
        matrices, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        good = demand(name, sample, control=False)
        responses = invoke(path, [good, good | dict(corrupt_ram="crc")],
                           gpu_budget=32 * 8192, ram_budget=32 * 8192)
        assert "error" not in responses[1] and responses[1]["call"]["gpu_hits"] == 24
        assert responses[1]["call"]["ram_hits"] == responses[1]["call"]["h2d"] == 0
        assert responses[1]["ram_resident"] == responses[0]["ram_resident"]

        for label, fault in (("identity-before", dict(mutate_before=True)), ("identity-after", dict(mutate_after=True)),
                             ("arithmetic", dict(arithmetic=True)), ("allocation", dict(malloc_failure_after=2)),
                             ("consumer", dict(consumer_failure_after=0)),
                             *((key, dict(exhaust_counter=key)) for key in ("ram_hits", "ram_bytes", "ram_copy", "ram_evictions"))):
            path = root / ("ram-fatal-" + label)
            _, samples = fixture(path)
            name, sample = next(iter(samples.items()))
            good = demand(name, sample, control=False)
            responses = invoke(path, [good, good | fault, good, dict(op="clear")], ram_budget=32 * 8192)
            initial, broken = responses[:2]
            assert "error" not in initial and "error" in broken and broken["poisoned"]
            assert broken["total"]["ssd_attempts"] == initial["total"]["ssd_attempts"]
            for response in responses[2:]:
                assert "poisoned" in response["error"] and response["total"] == broken["total"]

        # A verified RAM admission is independent of a later GPU consumer failure.
        path = root / "ram-admission-before-gpu-failure"
        _, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        good = demand(name, sample, control=False)
        responses = invoke(path, [good | dict(consumer_failure_after=0), good, dict(op="clear")],
                           gpu_budget=8192, ram_budget=32 * 8192)
        broken = responses[0]
        assert "error" in broken and broken["poisoned"]
        assert broken["ram_total"]["admissions"] == 1 and broken["gpu_total"]["admissions"] == 0
        assert broken["memory"]["ram_occupied"] == 8192 and broken["memory"]["gpu_occupied"] == 0
        assert broken["actual_weight_h2d"] == broken["total"]["h2d"] > 0
        assert broken["total"]["requests"] == broken["total"]["ssd_attempts"] == 1
        assert broken["total"]["computed"] == broken["total"]["ram_copy"] == 0
        for response in responses[1:]:
            assert "poisoned" in response["error"] and response["total"] == broken["total"]

        # Inject terminal CQEs only after the real read has relinquished its buffer.
        # A short/error optional load must roll back the whole stage, without negative caching.
        path = root / "completion-faults"
        matrices, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        for gpu_slots, ram_slots in ((0, 0), (32, 0), (0, 32), (1, 32)):
            for stage in (1, 2, 3):
                for chunk in (0, 3, 5):
                    for partial in (0, 4096):
                        before_fault = (stage * 6 if not (gpu_slots or ram_slots) else 0) + chunk
                        completions = [8192] * before_fault + ([4096, 0] if partial else [-errno.EIO])
                        operations = [demand(name, sample, stage), demand(name, sample, io_failure=True,
                                      read_completions=completions, control=False), demand(name, sample)]
                        responses = invoke(path, operations, gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
                        with ChunkedContainerReader(path) as reader:
                            check_gpu(operations, responses, matrices, reader, gpu_slots * 8192,
                                      (name, stage, chunk), ram_budget=ram_slots * 8192, failure_bytes=partial)
                        assert responses[1]["result"]["prefix"] == stage
                        assert responses[2]["result"]["prefix"] == 4
            responses = invoke(path, [demand(name, sample, read_completions=[-errno.EINTR], control=False)],
                               gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
            with ChunkedContainerReader(path) as reader:
                check_gpu([demand(name, sample)], responses, matrices, reader, gpu_slots * 8192, ram_budget=ram_slots * 8192)

        for partial in (0, 4096):
            for gpu_slots, ram_slots in ((0, 0), (2, 8)):
                good = demand(name, sample, control=False)
                responses = invoke(path, [good | dict(read_completions=[4096, 0] if partial else [-errno.EIO]),
                                         good, dict(op="clear")], gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
                broken = responses[0]
                expected = empty_counts() | dict(requests=1, ssd_attempts=1, physical=partial, logical=partial,
                                                 wasted_physical=partial, wasted_logical=partial)
                assert "error" in broken and broken["poisoned"] and broken["total"] == expected
                assert broken["actual_weight_h2d"] == broken["memory"]["gpu_occupied"] == broken["memory"]["ram_occupied"] == 0
                for response in responses[1:]:
                    assert "poisoned" in response["error"] and response["total"] == expected

        # Interrupt after a real kernel enqueue, not merely before compute starts.
        # First/middle/final positions exercise uncommitted and completed prior stages.
        path = root / "queued-compute-interruption"
        matrices, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        with ChunkedContainerReader(path) as reader:
            packets = sorted((r for r in reader.records if r.metadata["matrix_id"] == name),
                             key=lambda r: (r.stage, r.metadata["chunk_index"]))
        for gpu_slots, ram_slots, warm in ((0, 0, False), (32, 0, False), (32, 0, True),
                                           (0, 32, True), (1, 32, True)):
            for after in (0, 3, 7, 23):
                good = demand(name, sample, control=False)
                operations = ([good] if warm else []) + [good | dict(interrupt_compute_after=after), good, dict(op="clear")]
                responses = invoke(path, operations, gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
                baseline = responses[0]["total"] if warm else empty_counts()
                broken = responses[int(warm)]
                assert "error" in broken and broken["poisoned"] and broken["interrupted_consumers"] == 1
                delta = {k: v - baseline[k] for k, v in broken["total"].items()}
                assert delta["requests"] == after + 1 and delta["computed"] == after
                assert delta["discarded"] == after % 6
                committed = sum(p.length for p in packets[:after // 6 * 6])
                assert delta["applied"] == committed
                failed_stage_bytes = sum(p.length for p in packets[after // 6 * 6:after+1])
                assert delta["wasted_physical"] == (0 if warm else (after % 6 + 1) * 8192)
                assert delta["wasted_logical"] == (0 if warm else failed_stage_bytes)
                assert delta["wasted_h2d"] == (0 if warm and gpu_slots == 32 else failed_stage_bytes)
                assert broken["actual_weight_h2d"] == delta["h2d"]
                if warm:
                    assert delta["ssd_attempts"] == delta["logical"] == delta["physical"] == 0
                    assert delta["gpu_hits"] + delta["ram_hits"] == after + 1
                    assert delta["h2d"] == delta["ram_copy"] == delta["ram_bytes"]
                else:
                    assert delta["ssd_attempts"] == after + 1
                    assert delta["physical"] == (after + 1) * 8192
                    assert delta["h2d"] == delta["logical"] == sum(p.length for p in packets[:after+1])
                for response in responses[int(warm)+1:]:
                    assert "poisoned" in response["error"] and response["total"] == broken["total"]

        # Warm-cache failures must neither silently fall back nor permit later reuse.
        for label, fault in (("changed-before", dict(mutate_before=True)), ("changed-after", dict(mutate_after=True)),
                             ("arithmetic", dict(arithmetic=True)), ("allocation", dict(malloc_failure_after=2)),
                             ("counter", dict(exhaust_counter="requests")),
                             ("hit-counter", dict(exhaust_counter="gpu_hits")),
                             ("hit-bytes", dict(exhaust_counter="gpu_bytes")),
                             ("evictions", dict(exhaust_counter="evictions"))):
            path = root / ("gpu-fatal-" + label)
            matrices, samples = fixture(path)
            name = next(iter(samples))
            good = demand(name, samples[name], control=False)
            operations = [good, good | fault, good, dict(op="clear")]
            responses = invoke(path, operations, gpu_budget=32 * 8192)
            assert "error" not in responses[0]
            broken = responses[1]
            assert "error" in broken and broken["poisoned"], (label, broken)
            for response in responses[2:]:
                assert "poisoned" in response["error"] and response["total"] == broken["total"]
            expected_policy = responses[0]["gpu_total"] | (dict(evictions=2**64 - 1) if label == "evictions" else {})
            assert broken["gpu_total"] == expected_policy
            assert broken["total"]["h2d"] == responses[0]["total"]["h2d"]
            assert broken["total"]["ssd_attempts"] == responses[0]["total"]["ssd_attempts"]
            if label in ("changed-before", "arithmetic"):
                assert broken["total"]["gpu_hits"] == 1
            if label == "changed-after":
                assert broken["total"]["gpu_hits"] == responses[0]["total"]["requests"]

        path = root / "gpu-eviction-error"
        matrices, samples = fixture(path)
        first, second = list(samples)
        warm = demand(first, samples[first], control=False)
        failed = demand(second, samples[second], 1, control=False, consumer_failure_after=0)
        responses = invoke(path, [warm, failed, warm, dict(op="clear")], gpu_budget=8192)
        with ChunkedContainerReader(path) as reader:
            check_gpu([warm], responses[:1], matrices, reader, 8192)
            packet = next(r for r in reader.records if r.metadata["matrix_id"] == second and r.stage == 0)
        initial, broken = responses[:2]
        assert "error" in broken and broken["poisoned"] and broken["memory"]["gpu_occupied"] == 0
        expected = initial["total"].copy()
        for key, amount in dict(requests=1, ssd_attempts=1, logical=packet.length, h2d=packet.length,
                physical=(packet.length + 4095) // 4096 * 4096, wasted_logical=packet.length,
                wasted_h2d=packet.length, wasted_physical=(packet.length + 4095) // 4096 * 4096).items():
            expected[key] += amount
        assert broken["total"] == expected
        assert broken["gpu_total"] == initial["gpu_total"] | dict(evictions=initial["gpu_total"]["evictions"] + 1)
        for response in responses[2:]:
            assert "poisoned" in response["error"] and response["total"] == expected

        # Seeded end-to-end traces differ from the fixed pressure pattern above.
        path = root / "seeded-cache-replay"
        matrices, samples = fixture(path)
        for seed in (19, 77):
            rng = random.Random(seed)
            operations = []
            for index in range(40):
                if index % 13 == 0:
                    operations.append(dict(op="clear"))
                name = rng.choice(list(samples))
                operations.append(demand(name, samples[name], rng.randrange(1, 5), no_new_packet=True,
                    input=(np.asarray(samples[name]["input"]) * rng.choice((-1.25, 0.5, 1))).tolist(),
                    bias=samples[name]["bias"] if rng.randrange(2) else []))
            for gpu_slots, ram_slots in ((0, 7), (5, 9), (9, 5)):
                config = dict(gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
                first = invoke(path, operations, **config)
                assert invoke(path, operations, **config) == first
                with ChunkedContainerReader(path) as reader:
                    check_gpu(operations, first, matrices, reader, config["gpu_budget"], ram_budget=config["ram_budget"])

        # An unused residual pack is outside this call's touched set, but must be
        # checked as soon as a later call uses it, including fully warm tiers.
        for gpu_slots, ram_slots in ((32, 0), (0, 32), (1, 32)):
            for after in (False, True):
                path = root / f"warm-residual-identity-{gpu_slots}-{after}"
                _, samples = fixture(path)
                name, sample = next(iter(samples.items()))
                good = demand(name, sample, control=False)
                fault = good | dict(mutate_stage=3, **({"mutate_after": True} if after else {"mutate_before": True, "prefix": 2}))
                operations = [good, fault, good, dict(op="clear")]
                responses = invoke(path, operations, gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
                broken_index = 1 if after else 2
                if not after:
                    assert "error" not in responses[1] and responses[1]["result"]["prefix"] == 2
                broken = responses[broken_index]
                assert "error" in broken and broken["poisoned"]
                assert broken["total"]["ssd_attempts"] == responses[0]["total"]["ssd_attempts"]
                for response in responses[broken_index+1:]:
                    assert "poisoned" in response["error"] and response["total"] == broken["total"]

        path = root / "gpu-invalid-input"
        _, samples = fixture(path)
        name = next(iter(samples))
        good = demand(name, samples[name])
        operations = [good]
        for fault in (dict(prefix=0), dict(prefix=5), dict(input=[]), dict(bias=[0]),
                      dict(matrix="absent"), dict(nonfinite="input"), dict(nonfinite="bias")):
            operations += [good | fault, good]
        for gpu_slots, ram_slots in ((32, 0), (0, 32), (1, 32)):
            responses = invoke(path, operations, gpu_budget=gpu_slots * 8192, ram_budget=ram_slots * 8192)
            for i in range(1, len(responses), 2):
                bad, retry = responses[i:i+2]
                assert "error" in bad and not bad["poisoned"]
                for key in ("total", "gpu_total", "ram_total", "resident", "ram_resident", "memory"):
                    assert bad[key] == responses[i-1][key]
                assert "error" not in retry and retry["call"]["ssd_attempts"] == 0
                assert retry["call"]["gpu_hits"] + retry["call"]["ram_hits"] == retry["call"]["requests"]
                assert retry["actual_weight_h2d"] == retry["call"]["ram_copy"]

        path = root / "invalid-input"
        matrices, samples = fixture(path)
        name, sample = next(iter(samples.items()))
        good = demand(name, sample)
        bad = [good | dict(prefix=0), good | dict(prefix=5), good | dict(input=[]),
               good | dict(bias=[0]), good | dict(matrix="absent"),
               good | dict(nonfinite="input"), good | dict(nonfinite="bias")]
        operations = [op for invalid in bad for op in (invalid, good)]
        responses = invoke(path, operations)
        totals = empty_counts()
        with ChunkedContainerReader(path) as reader:
            for i, (op, response) in enumerate(zip(operations, responses)):
                if i % 2 == 0:
                    assert "error" in response and not response["poisoned"] and response["total"] == totals
                else:
                    check_success(op, response, matrices, reader, totals)
        for config in (dict(capacity=4096),):
            response = invoke(path, [good], **config)[0]
            assert "error" in response and not response["poisoned"] and response["total"] == empty_counts()

        # First/middle/last residual corruption; repeated calls cannot negative-cache it.
        for codec in (False, True):
            for stage in (1, 2, 3):
                for chunk in (0, 3, 5):
                    path = root / f"optional-{codec}-{stage}-{chunk}"
                    matrices, samples = fixture(path)
                    corrupt_chunk(path, name, stage, chunk, codec=codec)
                    operations = [demand(name, samples[name], prefix) for prefix in range(1, 5)]
                    operations += [dict(op="clear"), operations[-1]]
                    responses = invoke(path, operations)
                    totals = empty_counts()
                    with ChunkedContainerReader(path) as reader:
                        for op, response in zip(operations, responses):
                            check_success(op, response, matrices, reader, totals, (name, stage, chunk))
        for stage in (1, 3):
            path = root / f"missing-{stage}"
            matrices, samples = fixture(path)
            with ChunkedContainerReader(path) as reader:
                missing = next(r.pack_name for r in reader.records if r.stage == stage)
            (path / missing).unlink()  # This script's disposable fixture only.
            operations = [demand(name, samples[name], prefix) for prefix in range(1, 5)]
            responses = invoke(path, operations)
            with ChunkedContainerReader(path) as reader:
                totals = empty_counts()
                for op, response in zip(operations, responses):
                    check_success(op, response, matrices, reader, totals)

        # Reusing a warmed reader must not accept a changed pack on a later call.
        path = root / "changed-after-warm-call"
        matrices, samples = fixture(path)
        good = demand(name, samples[name], control=False)
        with ChunkedContainerReader(path) as reader:
            responses = invoke(path, [good, good | dict(mutate_before=True), good])
            totals = empty_counts()
            check_success(good, responses[0], matrices, reader, totals)
        totals["requests"] += 1
        totals["ssd_attempts"] += 1
        for response in responses[1:]:
            assert "error" in response and response["poisoned"] and response["total"] == totals

        for label, fault in [(f"alloc-{i}", dict(malloc_failure_after=i)) for i in range(4)] + [
                ("consumer-early", dict(consumer_failure_after=0)),
                ("consumer-late", dict(consumer_failure_after=7)),
                ("arithmetic", dict(arithmetic=True)), ("changed-before", dict(mutate_before=True)),
                ("changed-after", dict(mutate_after=True)), ("overflow", dict(exhaust_counter="requests")),
                ("byte-overflow", dict(exhaust_counter="physical")), ("base-crc", {}), ("base-codec", {})]:
            path = root / label
            _, samples = fixture(path)
            if label.startswith("base-"):
                corrupt_chunk(path, name, 0, 3, codec=label == "base-codec")
            with ChunkedContainerReader(path) as reader:
                packets = sorted([r for r in reader.records if r.metadata["matrix_id"] == name],
                                 key=lambda r: (r.stage, r.metadata["chunk_index"]))
            operation = demand(name, samples[name], control=False, **fault)
            operations = [operation, demand(name, samples[name], control=False), dict(op="clear")]
            responses = invoke(path, operations)
            first = responses[0]
            assert "error" in first and first["poisoned"], (label, first)
            for response in responses[1:]:
                assert "poisoned" in response.get("error", "") and response["poisoned"]
                assert response["total"] == first["total"]
            if label.startswith("alloc-"):
                assert first["total"] == empty_counts()
            if label == "overflow":
                assert first["total"] == (empty_counts() | dict(requests=2**64 - 1))
            if label == "byte-overflow":
                assert first["total"] == (empty_counts() | dict(physical=2**64 - 1))
            if label == "changed-before":
                assert first["total"] == (empty_counts() | dict(requests=1, ssd_attempts=1))
            if label.startswith(("base-", "consumer-")) or label in ("arithmetic", "changed-after"):
                count = (len(packets) if label == "changed-after" else 4 if label.startswith("base-")
                         else 8 if label == "consumer-late" else 1)
                completed = count if label == "changed-after" else count - 1
                h2d_count = completed if label.startswith("base-") else count
                committed = count if label == "changed-after" else 6 if label == "consumer-late" else 0
                physical = lambda entries: sum((r.length + 4095) // 4096 * 4096 for r in entries)
                expected = empty_counts() | dict(requests=count, ssd_attempts=count,
                    physical=physical(packets[:count]), logical=sum(r.length for r in packets[:count]),
                    h2d=sum(r.length for r in packets[:h2d_count]), computed=completed,
                    applied=sum(r.length for r in packets[:committed]), discarded=completed - committed,
                    wasted_physical=physical(packets[committed:count]),
                    wasted_logical=sum(r.length for r in packets[committed:count]),
                    wasted_h2d=sum(r.length for r in packets[committed:h2d_count]))
                assert first["total"] == expected, (label, first["total"], expected)
        print(f"{cases} persistent-session cases / {calls} calls: parity, rollback, counters, guards and poisoning pass")


if __name__ == "__main__":
    main()
