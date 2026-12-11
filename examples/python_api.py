#!/usr/bin/env python3
"""Minimal Python SDK example for running any packed HARP-Q model."""

from __future__ import annotations

import argparse
import sys

from harpq import HarpqModel


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a HARP-Q model pack from Python")
    parser.add_argument("pack_dir", help="Path to a packed HARP-Q model directory")
    parser.add_argument("--vram", default="12G", help="VRAM budget (e.g. 4G, 8G, 12G, 16G, auto)")
    parser.add_argument("--mode", default="auto", help="Engine mode override (e.g. paged_prog_p1_p2)")
    parser.add_argument("--prompt", default="Explain progressive quantization in two concise sentences.")
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    with HarpqModel(args.pack_dir, vram=args.vram, mode=args.mode) as model:
        print(f"Loaded: {model.plan.pack_info.model_name} ({model.plan.pack_info.format}, {model.plan.engine_mode})")
        sys.stdout.write("Assistant> ")
        sys.stdout.flush()
        for chunk in model.stream_chat(args.prompt, max_tokens=args.max_tokens):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        print("\n")
        tel = model.telemetry()
        last = tel.get("last_request") or {}
        print(
            f"[Metrics] {last.get('steady_tok_s', 0):.2f} tok/s | "
            f"TTFT {last.get('ttft_ms', 0):.1f} ms | "
            f"VRAM {tel['gpu_vram_used_gb']:.2f} GB | "
            f"Host RAM {tel['host_peak_rss_gb']:.3f} GB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
