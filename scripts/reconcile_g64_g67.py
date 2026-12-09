"""Independent Mac-side reconciliation & SHA-256 ledger generator for G64-G67 (Surpassing Colibri)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ledger-out", type=Path, required=True)
    args = ap.parse_args()

    r64 = json.loads((args.root / "out_g64/receipt_g64.json").read_text())
    r65 = json.loads((args.root / "out_g65/receipt_g65.json").read_text())
    r65b = json.loads((args.root / "out_g65/receipt_g65b.json").read_text())
    r65c = json.loads((args.root / "out_g65/receipt_g65c.json").read_text())
    r66 = json.loads((args.root / "out_g66/receipt_g66.json").read_text())
    r67 = json.loads((args.root / "out_g67/receipt_g67.json").read_text())

    # 1. Verify G64 Tensor Core WMMA + Speculative Exactness
    assert r64["host_nvidia_smi_exclusive_verified"] is True
    assert r64["part_b_wmma_g42_ppl"]["p3"] < 9.0
    assert r64["part_b_harpq_pp512"]["p2"]["median_ts"] > 5500.0
    assert r64["part_c_lossless_p3_speculative"]["code_refactor"]["lookup_to_p3"]["K4"]["exact_p3_match"] is True
    assert r64["part_c_lossless_p3_speculative"]["rag_doc_qa"]["lookup_to_p3"]["K6"]["exact_p3_match"] is True
    assert r64["part_c_lossless_p3_speculative"]["rag_doc_qa"]["lookup_to_p3"]["K6"]["median_ts"] > 400.0

    # 2. Verify G65 / G65-B / G65-C HQSP0002 (g=32 + matched RHT-32) beats Colibri Q4_K_M on Qwen3-1.7B!
    assert r65["qwen25_3b"]["zeroshot_800q_g32_sym_mse_p2"]["macro_avg_4task"] > 0.63
    assert r65b["qwen3_17b_variants"]["rht32_g32_sym_down_v_p3"]["wikitest_ppl"] < 26.5705
    assert r65c["format"] == "HQSP0002" and r65c["version"] == 2 and r65c["group_size"] == 32
    assert r65c["tamper_resilience_ok"] is True
    assert r65c["live_wikitest_16x512"]["down_v_p3"]["all511_ppl"] < 26.5705
    assert r65c["live_wikitest_16x512"]["p3"]["all511_ppl"] < 25.5047  # beats BF16!
    assert r65c["live_decode_tg64_d16"]["down_v_p3"]["median_ts"] > 208.3  # strictly faster than Colibri CUDA=1!

    # 3. Verify G66 Vertical x Horizontal MoE beats Static-Slab under Tight VRAM + Tamper Resilience + Colibri Part B!
    assert r66["telemetry_start"]["exclusive_idle"] is True
    assert r66["telemetry_end"]["exclusive_idle"] is True
    g66_a = r66["part_a_granite_live_odirect_tiering"]
    assert g66_a["tamper_resilience"]["crc32c_detected"] is True
    assert g66_a["tamper_resilience"]["zero_crash"] is True
    for bname, binfo in g66_a["tight_vram_budgets"].items():
        st_slab = binfo["strategies"]["static_slab_colibri_style"]
        st_zero = binfo["strategies"]["harpq_prog_delta_zerostall"]
        assert st_zero["telemetry"]["sync_stalls"] == 0, f"expected 0 stalls in {bname}"
        assert st_zero["steady_tok_s"] > st_slab["steady_tok_s"], f"expected faster decode in {bname}"
        assert st_zero["steady_p99_ms"] < st_slab["steady_p99_ms"], f"expected lower p99 in {bname}"
        assert st_zero["real_odirect_bytes_total"] < st_slab["real_odirect_bytes_total"], f"expected less I/O in {bname}"
    g66_b = r66["part_b_colibri_qwen3_coder_30b_vram_cliff"]["cuda_expert_gb_sweep"]
    for cap in ("cuda_expert_gb_4", "cuda_expert_gb_8", "cuda_expert_gb_12", "cuda_expert_gb_16", "cuda_expert_gb_auto"):
        assert g66_b[cap]["ok"] is True and g66_b[cap]["repeats_ok"] == 2
    assert g66_b["cuda_expert_gb_auto"]["median_ts"] > g66_b["cuda_expert_gb_16"]["median_ts"] > g66_b["cuda_expert_gb_4"]["median_ts"]

    # 4. Verify G67 Pure C++17/CUDA Standalone Runtime (Zero Python, <0.5 GB RSS, 32/32 exact parity, beats llama.cpp 5/5 depths!)
    assert r67["telemetry_pre_cpp"]["exclusive_idle"] is True
    assert r67["telemetry_pre_llama"]["exclusive_idle"] is True
    assert r67["harpq_run_cpp"]["cold_boot"]["crc32c_verified_packets"] == 673
    assert r67["harpq_run_cpp"]["cold_boot"]["peak_rss_gb"] < 0.5
    for m in ("p2", "q4tier", "p3"):
        assert r67["pytorch_vs_cpp_greedy_parity"][m]["exact_token_matches"] == 32
    for depth in ("16", "256", "512", "1024", "2048"):
        assert r67["head_to_head_decode"][depth]["p1"]["vs_llamacpp_pct"] > 45.0
        assert r67["head_to_head_decode"][depth]["p2"]["vs_llamacpp_pct"] > 14.0
        assert r67["head_to_head_decode"][depth]["q4tier"]["vs_llamacpp_pct"] > 9.0
        assert r67["head_to_head_decode"][depth]["q4_equal_attn"]["vs_llamacpp_pct"] > 3.5

    # Generate SHA-256 ledger for all G64-G67 artifacts
    files = sorted(p for p in args.root.rglob("*") if p.is_file() and not p.name.startswith("tmp_"))
    lines = [f"{sha256_file(p)}  {p.relative_to(args.root)}" for p in files]
    args.ledger_out.parent.mkdir(parents=True, exist_ok=True)
    args.ledger_out.write_text("\n".join(lines) + "\n")
    print(f"RECONCILIATION PASSED! Verified all G64-G67 assertions and wrote {len(lines)} SHA-256 digests to {args.ledger_out}")


if __name__ == "__main__":
    main()
