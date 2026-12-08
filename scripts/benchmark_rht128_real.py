"""G38: Real Mistral-7B BF16 weight & teacher-activation benchmark for RHT-128 progressive quantization.

Uses strictly disjoint calibration ([:1024]) and evaluation ([1024:]) rows from the sealed
Mistral BF16 teacher activation archive. Compares unrotated HARP-Q, RHT-128 HARP-Q (identical
payload bytes), and symmetric group-128 static RTN4 (plain and rotated controls).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from harpq.calibration import projection_errors, quantize_calibrated
from harpq.hadamard_rotation import (
    DEFAULT_RHT_SEED,
    quantize_rotated_progressive,
    rht128_forward,
    rht128_inverse,
)
from harpq.integrity import sha256_file as digest
from harpq.quantization import dequantize_prefix, quantize_progressive

ACT_PIN = "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5"


def symmetric_rtn4(weights, group_size=128):
    """Symmetric group-128 static 4-bit RTN control (levels [-7, 7], FP16 scale)."""
    w = np.asarray(weights, dtype=np.float32)
    rows, cols = w.shape
    assert cols % group_size == 0
    g = w.reshape(rows, cols // group_size, group_size)
    max_abs = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = (max_abs / 7.0).astype(np.float16).astype(np.float32)
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint(g / safe), -7, 7)
    return (q * scale).reshape(rows, cols).astype(np.float32)


def load_bf16_tensor(model_dir, tensor_name):
    for shard in sorted(Path(model_dir).glob("model-*-of-*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            if tensor_name in f.keys():
                return f.get_tensor(tensor_name).float().numpy()
    raise KeyError(f"tensor not found: {tensor_name}")


def run(args):
    act_meta_path = args.act_dir / "result.json"
    assert digest(act_meta_path) == ACT_PIN, "wrong teacher activation archive"
    act_meta = json.loads(act_meta_path.read_text())

    layers = [int(x) for x in args.layers.split(",")]
    roles = [x.strip() for x in args.roles.split(",")]
    results = []

    for layer in layers:
        act_path = args.act_dir / f"{layer:02d}.bf16"
        assert digest(act_path) == act_meta["acts"][layer]
        raw = np.fromfile(act_path, dtype="<u2").reshape(2048, 4096)
        x_all = torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
        x_cal = x_all[:1024]
        x_eval = x_all[1024:]
        m2_plain = np.mean(x_cal.astype(np.float64) ** 2, axis=0)
        x_cal_rot = rht128_forward(x_cal, seed=args.seed).astype(np.float32)
        m2_rot = np.mean(x_cal_rot.astype(np.float64) ** 2, axis=0)

        for role in roles:
            tname = f"model.layers.{layer}.mlp.{role}.weight"
            t0 = time.perf_counter()
            w = load_bf16_tensor(args.model_dir, tname)
            if args.max_rows and w.shape[0] > args.max_rows:
                # Deterministic full-tile slice if bounded smoke requested
                w = w[: args.max_rows].copy()

            q_plain = quantize_progressive(w)
            q_cal = quantize_calibrated(w, input_second_moment=m2_plain)
            q_rht_plain = quantize_rotated_progressive(w, seed=args.seed, calibrated=False)
            q_rht_cal = quantize_rotated_progressive(
                w, seed=args.seed, calibrated=True, rotated_input_second_moment=m2_rot
            )
            assert q_rht_plain.payload_bytes == q_plain.payload_bytes == q_cal.payload_bytes == q_rht_cal.payload_bytes

            w_rtn4 = symmetric_rtn4(w)
            w_rot = rht128_forward(w, seed=args.seed).astype(np.float32)
            w_rtn4_rht = rht128_inverse(symmetric_rtn4(w_rot), w.shape[1], seed=args.seed).astype(np.float32)

            entry = {
                "layer": layer,
                "role": role,
                "shape": list(w.shape),
                "payload_bytes": q_plain.payload_bytes,
                "seed": args.seed,
                "rtn4_plain": projection_errors(w, w_rtn4, x_eval),
                "rtn4_rht128": projection_errors(w, w_rtn4_rht, x_eval),
                "prefixes": {},
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            for p in (1, 2, 3, 4):
                entry["prefixes"][f"p{p}"] = {
                    "harpq_plain": projection_errors(w, dequantize_prefix(q_plain, p), x_eval),
                    "harpq_cal": projection_errors(w, dequantize_prefix(q_cal, p), x_eval),
                    "rht128_plain": projection_errors(w, q_rht_plain.dequantize(p), x_eval),
                    "rht128_cal": projection_errors(w, q_rht_cal.dequantize(p), x_eval),
                }
            results.append(entry)
            p1 = entry["prefixes"]["p1"]
            p2 = entry["prefixes"]["p2"]
            print(
                f"L{layer:02d} {role:9s} ({w.shape[0]}x{w.shape[1]}) [{entry['elapsed_s']:.1f}s] | "
                f"p1 relMSE: cal={p1['harpq_cal']['output_relative_mse']:.5f} -> rht_cal={p1['rht128_cal']['output_relative_mse']:.5f} | "
                f"p2 relMSE: cal={p2['harpq_cal']['output_relative_mse']:.5f} -> rht_cal={p2['rht128_cal']['output_relative_mse']:.5f} "
                f"(RTN4={entry['rtn4_plain']['output_relative_mse']:.5f}, RTN4+RHT={entry['rtn4_rht128']['output_relative_mse']:.5f})",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(
            {
                "act_pin": ACT_PIN,
                "seed": args.seed,
                "layers": layers,
                "roles": roles,
                "max_rows": args.max_rows,
                "results": results,
            },
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    print("WROTE:", args.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--act-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default="0,1,7,13,20,31")
    ap.add_argument("--roles", default="gate_proj,up_proj")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
