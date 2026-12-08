"""G39: Real Mistral-7B BF16 benchmark for symmetric mid-riser 2+2+2+2 (+ RHT-128).

Evaluates the exact same 12 full 14336x4096 Mistral-7B BF16 MLP matrices and held-out
teacher evaluation rows ([1024:]) as G38, comparing:
  - sym_nested (plain & RHT-128): single FP16 scale across all 4 stages (2.125/4.125/6.125/8.125 bpw)
  - sym_clipped_rht128: single FP16 scale for p1+p2 (4.125 bpw, identical to RTN4) + adaptive p3/p4
  - Direct cross-check against G38's harpq_plain, harpq_cal, rht128_cal, RTN4, and RTN4+RHT128.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from harpq.calibration import projection_errors
from harpq.hadamard_rotation import DEFAULT_RHT_SEED
from harpq.integrity import sha256_file as digest
from harpq.symmetric_progressive import quantize_symmetric_progressive

ACT_PIN = "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5"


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

    g38_by_key = {}
    if args.g38_json:
        g38 = json.loads(args.g38_json.read_text())
        for row in g38["results"]:
            g38_by_key[(row["layer"], row["role"])] = row

    layers = [int(x) for x in args.layers.split(",")]
    roles = [x.strip() for x in args.roles.split(",")]
    results = []

    for layer in layers:
        act_path = args.act_dir / f"{layer:02d}.bf16"
        assert digest(act_path) == act_meta["acts"][layer]
        raw = np.fromfile(act_path, dtype="<u2").reshape(2048, 4096)
        x_all = torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
        x_eval = x_all[1024:]

        for role in roles:
            tname = f"model.layers.{layer}.mlp.{role}.weight"
            t0 = time.perf_counter()
            w = load_bf16_tensor(args.model_dir, tname)

            q_nest = quantize_symmetric_progressive(w, mode="nested", rotated=False, seed=args.seed)
            q_nest_rht = quantize_symmetric_progressive(w, mode="nested", rotated=True, seed=args.seed)
            q_clip_rht = quantize_symmetric_progressive(
                w, mode="clipped_nested", rotated=True, seed=args.seed, p1_weight=args.p1_weight
            )

            entry = {
                "layer": layer,
                "role": role,
                "shape": list(w.shape),
                "seed": args.seed,
                "p1_weight": args.p1_weight,
                "prefix_bytes": {
                    f"p{p}": {
                        "sym_nested": q_nest.prefix_payload_bytes(p),
                        "sym_nested_rht128": q_nest_rht.prefix_payload_bytes(p),
                        "sym_clipped_rht128": q_clip_rht.prefix_payload_bytes(p),
                    }
                    for p in (1, 2, 3, 4)
                },
                "prefixes": {},
            }
            for p in (1, 2, 3, 4):
                entry["prefixes"][f"p{p}"] = {
                    "sym_nested": projection_errors(w, q_nest.dequantize(p), x_eval),
                    "sym_nested_rht128": projection_errors(w, q_nest_rht.dequantize(p), x_eval),
                    "sym_clipped_rht128": projection_errors(w, q_clip_rht.dequantize(p), x_eval),
                }
            entry["elapsed_s"] = round(time.perf_counter() - t0, 2)
            results.append(entry)

            p1 = entry["prefixes"]["p1"]
            p2 = entry["prefixes"]["p2"]
            p4 = entry["prefixes"]["p4"]
            ref = g38_by_key.get((layer, role))
            ref_str = ""
            if ref:
                ref_str = (
                    f" | G38 p2_cal={ref['prefixes']['p2']['harpq_cal']['output_relative_mse']:.5f}"
                    f" RTN4={ref['rtn4_plain']['output_relative_mse']:.5f}"
                    f" RTN4+RHT={ref['rtn4_rht128']['output_relative_mse']:.5f}"
                )
            print(
                f"L{layer:02d} {role:9s} [{entry['elapsed_s']:5.1f}s] | "
                f"p1 nest_rht={p1['sym_nested_rht128']['output_relative_mse']:.5f} clip_rht={p1['sym_clipped_rht128']['output_relative_mse']:.5f} | "
                f"p2 nest={p2['sym_nested']['output_relative_mse']:.5f} nest_rht={p2['sym_nested_rht128']['output_relative_mse']:.5f} "
                f"clip_rht={p2['sym_clipped_rht128']['output_relative_mse']:.5f} | "
                f"p4 nest_rht={p4['sym_nested_rht128']['output_relative_mse']:.6f}{ref_str}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "act_pin": ACT_PIN,
                "seed": args.seed,
                "p1_weight": args.p1_weight,
                "layers": layers,
                "roles": roles,
                "results": results,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    print("WROTE:", args.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--act-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--g38-json", type=Path, default=None)
    ap.add_argument("--layers", default="0,1,7,13,20,31")
    ap.add_argument("--roles", default="gate_proj,up_proj")
    ap.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    ap.add_argument("--p1-weight", type=float, default=0.02)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
