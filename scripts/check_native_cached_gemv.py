#!/usr/bin/env python3
"""NumPy/serial parity, independent traffic accounting and persistent-session failures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_native_chunks import fixture, corrupt_chunk, ChunkedContainerReader, progressive_matmul


def empty_counts():
    return dict(requests=0, ssd_attempts=0, gpu_hits=0, ram_hits=0, physical=0, logical=0,
                h2d=0, applied=0, computed=0, discarded=0, wasted_physical=0,
                wasted_logical=0, wasted_h2d=0, ram_copy=0, gpu_bytes=0)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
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
                assert response["memory"]["host"] == response["memory"]["streaming"] == config.get("capacity", 8192)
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
        for config in (dict(capacity=4096), dict(ram_budget=8192)):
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
