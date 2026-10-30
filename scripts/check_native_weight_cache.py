#!/usr/bin/env python3
"""Compare native policy decisions with independent Python replay (no CUDA)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harpq.weight_cache import CacheConfig, CacheKey, WeightCachePolicy


def demand(name="a", chunk=0, stage=0, length=20, success=True):
    return dict(op="demand", key=dict(matrix_id=name, chunk_index=chunk, stage=stage),
                logical_bytes=length, load_succeeded=success)


def expected(config, operations):
    model = WeightCachePolicy(CacheConfig(**config))
    result = []
    for op in operations:
        event = None
        error = False
        try:
            if op["op"] == "demand":
                event = model.demand(CacheKey(**op["key"]), op["logical_bytes"],
                                     load_succeeded=op.get("load_succeeded", True)).to_dict()
            elif op["op"] == "clear":
                model.clear()
            elif op["op"] in ("hold", "release"):
                getattr(getattr(model, op["tier"]), op["op"])(CacheKey(**op["key"]))
            else:
                raise ValueError("invalid operation")
        except (ValueError, TypeError, OverflowError):
            error = True
        result.append(dict(error=error, event=event, snapshot=model.snapshot()))
    return result


def cases():
    cap = 4096
    for g, r in ((4, 0), (0, 4)):
        config = dict(packet_capacity_bytes=cap, gpu_cache_bytes=g * cap, ram_cache_bytes=r * cap)
        yield config, [demand(stage=stage, length=20 + stage) for _ in range(2) for stage in range(4)]
    for g, r in ((0, 0), (1, 1), (8, 0), (0, 8), (3, 8), (8, 3)):
        config = dict(packet_capacity_bytes=cap, gpu_cache_bytes=g * cap, ram_cache_bytes=r * cap)
        sequence = [demand(name, chunk, stage, length=20 + stage)
                    for _ in range(3) for stage in range(4)
                    for name in ("a", "İ") for chunk in (2, 10)]
        sequence += [dict(op="clear"), dict(op="clear")]
        sequence += [demand(), demand(length=21), demand(length=cap + 1), demand(stage=4),
                     demand("failed", success=False), demand("failed")]
        yield config, sequence
    # A held higher residual protects every ancestor from suffix eviction.
    config = dict(packet_capacity_bytes=cap, gpu_cache_bytes=3 * cap, ram_cache_bytes=3 * cap)
    last = demand(stage=2)["key"]
    yield config, [demand(stage=s) for s in range(3)] + [
        dict(op="hold", tier="gpu", key=last), dict(op="hold", tier="ram", key=last),
        demand("b"), dict(op="clear"), dict(op="release", tier="gpu", key=last),
        dict(op="release", tier="ram", key=last), demand("b"), dict(op="clear")]
    for seed in range(20):
        rng = random.Random(seed)
        config = dict(packet_capacity_bytes=cap, gpu_cache_bytes=rng.randrange(9) * cap,
                      ram_cache_bytes=rng.randrange(9) * cap)
        ops = [demand(rng.choice(("a", "z", "İ", "😀")), rng.choice((0, 2, 10)),
                      rng.randrange(4), success=rng.random() > 0.1)
               if rng.random() > 0.05 else dict(op="clear") for _ in range(160)]
        yield config, ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-probe", type=Path, required=True)
    args = parser.parse_args()
    probe = str(args.policy_probe.resolve())
    count = events = 0
    for config, operations in cases():
        reference = expected(config, operations)
        run = subprocess.run([probe], input=json.dumps(dict(config=config, operations=operations)),
                             capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, run.stderr
        actual = json.loads(run.stdout)
        assert len(actual) == len(reference), (count, "event count")
        for index, (left, right) in enumerate(zip(actual, reference)):
            assert left == right, (count, index, operations[index], left, right)
        count += 1
        events += len(operations)
    run = subprocess.run([probe, "--self-test"], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    print(f"{count} policy traces / {events} events match; native boundary tests pass")


if __name__ == "__main__":
    main()
