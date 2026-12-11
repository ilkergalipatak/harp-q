"""Reconcile and seal the G75 GLM-5.3 (744B) Batched Prefill + Native blk.78 MTP + 4x RTX 4090 Pipeline receipt."""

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

    assert data["gate"] == "G75", f"Unexpected gate: {data['gate']}"
    mtp = data["mtp_manifest"]
    assert mtp["format"] == "HQMTP001"
    assert mtp["version"] == 1
    assert mtp["mtp_layer"] == 78
    assert mtp["n_experts"] == 256
    assert mtp["top_k"] == 8

    assert data["synthetic_3gpu_pipeline_parity"]["tokens_exact"] is True
    audit = data["parity_audit"]
    assert audit["vram15_1gpu_vs_pipe4x_p2_exact_first_19"] is True
    assert audit["pipe4x_p2_code_k0_vs_mtp1_exact_all_35"] is True

    runs = data["runs"]
    g74 = data["g74_baselines"]

    # G75-A: Strict <16 GB VRAM & <0.5 GB Host RAM batched prefill TTFT >= 2.2x faster than G74 sequential!
    for suffix, g74_key in (
        ("vram15_batch_p2", "vram15_paged_p2"),
        ("vram15_batch_prog", "vram15_paged_prog_p1_p2"),
        ("vram15_batch_p1", "vram15_paged_p1"),
    ):
        r = runs[suffix]
        assert r["gpu_vram_used_gb"] < 16.0, f"{suffix} exceeded 16 GB VRAM: {r['gpu_vram_used_gb']}"
        assert r["host_peak_rss_gb"] < 0.5, f"{suffix} exceeded 0.5 GB Host RSS: {r['host_peak_rss_gb']}"
        assert r["batch_prefill"] is True
        speedup = g74[g74_key]["ttft_ms"] / r["ttft_ms"]
        assert speedup >= 2.2, f"{suffix} TTFT speedup {speedup:.2f}x < 2.2x"

    # G75-C: 4x RTX 4090 Full Layer-Pipeline strictly faster than 1-GPU <16 GB with <0.6 GB Host RSS (zero host mirror)!
    for k4, k1 in (
        ("pipe4x_p2_prose", "vram15_batch_p2"),
        ("pipe4x_prog_prose", "vram15_batch_prog"),
        ("pipe4x_p1_prose", "vram15_batch_p1"),
    ):
        r4 = runs[k4]
        r1 = runs[k1]
        assert r4["total_gpu_count"] == 4
        assert r4["gpu_vram_used_gb"] < 24.0
        assert r4["host_peak_rss_gb"] < 0.6
        assert r4["steady_tok_s"] > r1["steady_tok_s"] * 1.4
        assert r4["steady_odirect_gb_per_tok"] < r1["steady_odirect_gb_per_tok"] * 0.4

    # G75-B: Native blk.78 MTP verified real acceptance & net speedup on high-L1-hit 4x4090 pipeline!
    m_p1_code = runs["pipe4x_p1_mtp1_code"]
    k0_p1_code = runs["pipe4x_p1_k0_code"]
    m_p1_prose = runs["pipe4x_p1_mtp1_prose"]
    k0_p1_prose = runs["pipe4x_p1_prose"]
    m_p2_code = runs["pipe4x_p2_mtp1_code"]
    m_v15 = runs["vram15_p1_mtp1_code"]

    assert m_p1_code["steady_tok_s"] > k0_p1_code["steady_tok_s"] * 1.10
    assert m_p1_prose["steady_tok_s"] > k0_p1_prose["steady_tok_s"] * 1.10
    assert m_p2_code["mtp_accept_rate_pct"] >= 65.0
    assert m_v15["gpu_vram_used_gb"] < 16.0 and m_v15["host_peak_rss_gb"] < 0.5

    sha = hashlib.sha256(raw).hexdigest()
    args.out_sha.parent.mkdir(parents=True, exist_ok=True)
    args.out_sha.write_text(f"{sha}  {args.receipt.name}\n", encoding="utf-8")

    ttft_sp = g74["vram15_paged_p2"]["ttft_ms"] / runs["vram15_batch_p2"]["ttft_ms"]
    print(
        f"RECONCILED G75 OK | sha256={sha} | "
        f"G75-A <16GB TTFT={runs['vram15_batch_p2']['ttft_ms']/1e3:.2f}s ({ttft_sp:.2f}x vs G74) | "
        f"G75-C 4x4090 pipe(p2={runs['pipe4x_p2_prose']['steady_tok_s']:.3f}, "
        f"prog={runs['pipe4x_prog_prose']['steady_tok_s']:.3f}, "
        f"p1={runs['pipe4x_p1_prose']['steady_tok_s']:.3f} tok/s, RSS={runs['pipe4x_p1_prose']['host_peak_rss_gb']:.3f}G) | "
        f"G75-B blk.78 MTP(code_p2_acc={m_p2_code['mtp_accept_rate_pct']:.1f}% 35/35 exact, "
        f"code_p1={m_p1_code['steady_tok_s']:.3f} tok/s +{100*(m_p1_code['steady_tok_s']/k0_p1_code['steady_tok_s']-1):.1f}%, "
        f"prose_p1={m_p1_prose['steady_tok_s']:.3f} tok/s +{100*(m_p1_prose['steady_tok_s']/k0_p1_prose['steady_tok_s']-1):.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
