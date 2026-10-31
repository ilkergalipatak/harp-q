#!/usr/bin/env python3
"""Independent all-prefix NumPy and byte-counter checks for the persistent session."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_native_chunks import fixture, ChunkedContainerReader, progressive_matmul


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="harpq-cache-gemv-",
                                     dir=os.environ.get("HARPQ_DIRECT_IO_TEST_DIR")) as directory:
        path = Path(directory) / "valid"
        matrices, samples = fixture(path)
        operations = []
        for repeat in range(2):
            operations.append(dict(op="clear"))
            for prefix in range(1, 5):
                for name, sample in samples.items():
                    operations.append(dict(matrix=name, prefix=prefix,
                        input=(np.asarray(sample["input"]) * (1 if repeat == 0 else -0.75)).tolist(),
                        bias=sample["bias"] if repeat == 0 else []))
        process = subprocess.run([str(args.probe.resolve()), str(path), "--gemv"],
                                 input=json.dumps(dict(operations=operations)),
                                 text=True, capture_output=True, timeout=60)
        assert process.returncode == 0, process.stderr
        responses = json.loads(process.stdout)
        demands = [op for op in operations if op.get("op") != "clear"]
        assert len(responses) == len(demands)
        totals = {}
        with ChunkedContainerReader(path) as reader:
            for operation, response in zip(demands, responses):
                result = response["result"]
                expected = progressive_matmul(operation["input"], matrices[operation["matrix"]],
                    prefix=operation["prefix"], bias=operation["bias"] or None)
                np.testing.assert_allclose(result["output"], expected, atol=2e-4, rtol=2e-4)
                records = [r for r in reader.records if r.metadata["matrix_id"] == operation["matrix"]
                           and r.stage < operation["prefix"]]
                logical = sum(r.length for r in records)
                physical = sum((r.length + 4095) // 4096 * 4096 for r in records)
                counts = dict(requests=len(records), ssd_attempts=len(records), gpu_hits=0, ram_hits=0,
                    physical=physical, logical=logical, h2d=logical, applied=logical, computed=len(records),
                    discarded=0, wasted_physical=0, wasted_logical=0, wasted_h2d=0, ram_copy=0)
                assert response["call"] == counts, (response["call"], counts)
                for key, value in counts.items():
                    totals[key] = totals.get(key, 0) + value
                assert response["total"] == totals
        print(f"{len(responses)} persistent all-prefix calls match NumPy/serial and independent counters")


if __name__ == "__main__":
    main()
