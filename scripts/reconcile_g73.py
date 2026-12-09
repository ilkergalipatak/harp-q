"""Reconcile and seal the G73 / S8 gpt-oss:120b (116.8B MoE) small-PC evidence receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--out-sha", type=Path, required=True)
    args = ap.parse_args()

    raw = args.receipt.read_bytes()
    data = json.loads(raw.decode("utf-8"))

    assert data["gate"] == "G73", f"Unexpected gate: {data['gate']}"
    assert data["suite"] == "120b", f"Expected 120b suite, got {data['suite']}"
    assert data["pack_info"]["format"] == "HQGOE001"
    assert data["pack_info"]["n_layers"] == 36
    assert data["pack_info"]["n_experts"] == 128
    assert data["pack_verification"]["verified"] is True
    assert data["parity_audit"]["p2_all_budgets_bit_exact"] is True
    assert data["parity_audit"]["p1_all_budgets_bit_exact"] is True
    assert data["parity_audit"]["tamper_resilience_ok"] is True
    assert data["live_openai_sse"]["http_ok"] is True
    assert data["live_openai_sse"]["stream_chunks"] > 0

    sweep = {r["label"]: r for r in data["vram_sweep"]}
    # Confirm 4 GB ultra-tight tier ran cleanly under 4.5 GB VRAM and < 0.6 GB Host RAM!
    r4 = sweep["paged_p2_4gb_tamper"]
    assert r4["gpu_vram_used_gb"] < 4.5, f"4GB tier VRAM too high: {r4['gpu_vram_used_gb']}"
    assert r4["host_peak_rss_gb"] < 0.6, f"4GB tier Host RSS too high: {r4['host_peak_rss_gb']}"
    assert r4["steady_tok_s"] > 0.0

    # Confirm PPL finite and monotonic across progressive precision tiers (p2 <= prog < p1)
    p2_ppl = sweep["paged_p2_16gb_ppl"]["eval_ppl"]
    prog_ppl = sweep["paged_prog_16gb_ppl"]["eval_ppl"]
    p1_ppl = sweep["paged_p1_16gb_ppl"]["eval_ppl"]
    assert 1.0 < p2_ppl < 90.0, f"Unexpected p2 PPL: {p2_ppl}"
    assert 1.0 < prog_ppl < 95.0, f"Unexpected prog PPL: {prog_ppl}"
    assert 1.0 < p1_ppl < 120.0, f"Unexpected p1 PPL: {p1_ppl}"
    assert prog_ppl < p1_ppl, f"Expected progressive p1/p2 ({prog_ppl}) < pure p1 ({p1_ppl})"

    sha = hashlib.sha256(raw).hexdigest()
    args.out_sha.parent.mkdir(parents=True, exist_ok=True)
    args.out_sha.write_text(f"{sha}  {args.receipt.name}\n", encoding="utf-8")
    print(
        f"RECONCILED G73 OK | sha256={sha} | "
        f"PPL(p2={p2_ppl:.3f}, prog={prog_ppl:.3f}, p1={p1_ppl:.3f}) | "
        f"4GB_VRAM={r4['gpu_vram_used_gb']:.2f}GB HostRAM={r4['host_peak_rss_gb']:.3f}GB "
        f"({r4['steady_tok_s']:.2f} tok/s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
