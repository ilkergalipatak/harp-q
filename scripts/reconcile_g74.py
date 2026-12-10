"""Reconcile and seal the G74 GLM-5.3 (744B MoE + Absorbed MLA) small-PC evidence receipt."""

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

    assert data["gate"] == "G74", f"Unexpected gate: {data['gate']}"
    pinfo = data["pack_info"]
    assert pinfo["format"] == "HQGLM001", f"Unexpected format: {pinfo.get('format')}"
    assert pinfo["n_layers"] == 78
    assert pinfo["n_dense_layers"] == 3
    assert pinfo["n_moe_layers"] == 75
    assert pinfo["n_experts"] == 256
    assert pinfo["top_k"] == 8
    assert data["pack_verification"]["verified"] is True

    audit = data["parity_audit"]
    assert audit["p2_all_3_tiers_bit_exact"] is True
    assert audit["p1_all_3_tiers_bit_exact"] is True
    assert audit["tamper_p2_15gb_ok"] is True
    assert audit["tamper_prog_15gb_ok"] is True
    assert audit["tamper_p2_16gb_ok"] is True
    assert audit["tamper_prog_16gb_ok"] is True

    runs = data["vram_runs"]
    # Strict < 16.0 GB VRAM and < 0.5 GB Host RAM invariant on 744B model!
    for m in ("paged_p2", "paged_prog_p1_p2", "paged_p1"):
        r15 = runs[f"vram15_{m}"]
        assert r15["gpu_vram_used_gb"] < 16.0, f"vram15_{m} exceeded 16 GB: {r15['gpu_vram_used_gb']}"
        assert r15["host_peak_rss_gb"] < 0.5, f"vram15_{m} Host RSS too high: {r15['host_peak_rss_gb']}"
        assert r15["steady_tok_s"] > 0.0
        r24 = runs[f"vram24_{m}"]
        assert r24["gpu_vram_used_gb"] < 24.0, f"vram24_{m} exceeded 24 GB: {r24['gpu_vram_used_gb']}"
        assert r24["host_peak_rss_gb"] < 0.5
        assert r24["steady_tok_s"] > 0.0

    # Progressive split-pool strictly beats uniform paged_p2 on speed & SSD traffic at every tier!
    for tier in ("vram15", "vram16", "vram24"):
        p2 = runs[f"{tier}_paged_p2"]
        prog = runs[f"{tier}_paged_prog_p1_p2"]
        p1 = runs[f"{tier}_paged_p1"]
        assert prog["steady_tok_s"] > p2["steady_tok_s"], f"{tier}: prog not faster than p2"
        assert prog["steady_odirect_gb_per_tok"] < p2["steady_odirect_gb_per_tok"], f"{tier}: prog not less SSD"
        assert p1["steady_tok_s"] > prog["steady_tok_s"], f"{tier}: p1 not faster than prog"

    # BOS-prefixed PPL finite and progressive beats pure p1
    ppl = data["ppl_bos_64t"]
    p2_ppl = ppl["paged_p2"]["eval_ppl"]
    prog_ppl = ppl["paged_prog_p1_p2"]["eval_ppl"]
    p1_ppl = ppl["paged_p1"]["eval_ppl"]
    assert 1.0 < p2_ppl < 500.0
    assert 1.0 < prog_ppl < 500.0
    assert 1.0 < p1_ppl < 1000.0
    assert prog_ppl < p1_ppl, f"Expected prog PPL ({prog_ppl}) < p1 PPL ({p1_ppl})"

    # Live --serve-stdio verified
    turns = data["serve_stdio_live"]["turns"]
    assert len(turns) >= 2
    for t in turns:
        assert len(t["token_ids"]) > 0 and len(t["text"].strip()) > 0

    sha = hashlib.sha256(raw).hexdigest()
    args.out_sha.parent.mkdir(parents=True, exist_ok=True)
    args.out_sha.write_text(f"{sha}  {args.receipt.name}\n", encoding="utf-8")
    r15_p2 = runs["vram15_paged_p2"]
    r15_prog = runs["vram15_paged_prog_p1_p2"]
    r24_prog = runs["vram24_paged_prog_p1_p2"]
    print(
        f"RECONCILED G74 OK | sha256={sha} | "
        f"15GB({r15_p2['gpu_vram_used_gb']:.2f}G VRAM, {r15_p2['host_peak_rss_gb']:.3f}G RAM): "
        f"p2={r15_p2['steady_tok_s']:.3f}, prog={r15_prog['steady_tok_s']:.3f} tok/s | "
        f"24GB prog={r24_prog['steady_tok_s']:.3f} tok/s | "
        f"BOS_PPL(p2={p2_ppl:.2f}, prog={prog_ppl:.2f}, p1={p1_ppl:.2f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
