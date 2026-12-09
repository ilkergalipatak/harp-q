"""Cross-language parity verifier: Python symmetric_progressive vs C++ native SymmetricLinearFused."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.symmetric_progressive import quantize_symmetric_progressive


def write_fixture(path: Path, q, x: np.ndarray, prefix: int) -> None:
    rows, cols = q.original_shape
    pad_r, pad_c = q.padded_shape
    expected = q.matmul(x, prefix).astype(np.float32)
    with path.open("wb") as f:
        f.write(struct.pack("<8Q", rows, cols, pad_r, pad_c, int(q.rotated), q.stage_count, prefix, q.group_size))
        if q.rotated:
            signs = rht128_signs(pad_c, q.seed).astype(np.int8)
            f.write(signs.tobytes())
        for stage in q.stages:
            f.write(struct.pack("<Q", len(stage.packed_codes)))
            f.write(stage.packed_codes)
            if stage.scales is None:
                f.write(struct.pack("<Q", 0))
            else:
                raw_u16 = np.ascontiguousarray(stage.scales, dtype="<f2").view("<u2").reshape(-1)
                f.write(struct.pack("<Q", raw_u16.size))
                f.write(raw_u16.tobytes())
        f.write(np.ascontiguousarray(x, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(expected, dtype="<f4").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", type=Path, required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(20261208)
    cases = [
        ((128, 256), "nested", False, 128),
        ((128, 256), "nested", True, 128),
        ((130, 150), "nested", True, 128),
        ((256, 512), "clipped_nested", True, 128),
        ((130, 150), "adaptive", True, 128),
        ((128, 256), "nested", True, 64),
        ((130, 150), "nested", True, 32),
        ((256, 512), "nested", False, 32),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        checked = 0
        for idx, (shape, mode, rotated, gs) in enumerate(cases):
            w = rng.normal(0.0, 0.06, size=shape).astype(np.float32)
            x = rng.normal(0.0, 1.0, size=(shape[1],)).astype(np.float32)
            q = quantize_symmetric_progressive(
                w, mode=mode, rotated=rotated, seed=DEFAULT_RHT_SEED + idx, group_size=gs
            )
            for prefix in (1, 2, 3, 4):
                fp = tmp_path / f"case_{idx}_p{prefix}.bin"
                write_fixture(fp, q, x, prefix)
                res = subprocess.run(
                    [str(args.probe), "--verify-fixture", str(fp)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    sys.stderr.write(res.stdout + res.stderr)
                    raise SystemExit(res.returncode)
                assert "PARITY_OK" in res.stdout, res.stdout
                checked += 1
        print(f"Python <-> C++ symmetric_progressive parity passed across all {checked} cases!")


if __name__ == "__main__":
    main()
