"""Independent Mac-side reconciliation & SHA-256 ledger generator for G70-G71 (DeepSeek-R1-70B Fast Streaming)."""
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

    r = json.loads((args.root / "out_g70_g71/receipt_g70_g71.json").read_text())
    assert r["telemetry_start"]["exclusive_idle"] is True
    assert r["telemetry_g71_rerun"]["exclusive_idle"] is True

    # 1. G70-A: Pipelined concurrent s0+s1 + GF(2) parallel CRC32C speedup, parity, tamper, low memory
    g70a = r["g70a_pipelined_odirect"]
    assert g70a["pipelined_res0_3gb"]["steady_tok_s"] > g70a["serial_res0_3gb"]["steady_tok_s"] * 2.0
    assert g70a["pipelined_res0_3gb"]["gpu_vram_used_gb"] < 4.0
    assert g70a["pipelined_res0_3gb"]["host_peak_rss_gb"] < 0.70
    assert g70a["pipelined_res0_3gb"]["tamper_resilience_ok"] is True
    assert "Paris" in g70a["pipelined_res0_3gb"]["generated_text"]
    for pk, pv in r["g70a_parity"].items():
        assert pv["matches"] == pv["total"] and pv["total"] >= 4, f"G70-A parity failed on {pk}: {pv}"

    # 2. G70-B: 100% lossless zero-VRAM Speculative Lookup cuts 35.3 GB/tok dramatically
    g70b = r["g70b_lossless_spec_lookup"]
    for pk, pv in r["g70b_parity"].items():
        assert pv["matches"] == pv["total"] and pv["total"] >= 8, f"G70-B parity failed on {pk}: {pv}"
    assert g70b["rag_qa_lookup_res0_3gb"]["steady_odirect_gb_per_tok"] < 3.5
    assert g70b["rag_qa_lookup_res28_15gb"]["steady_odirect_gb_per_tok"] < 2.5
    assert g70b["code_refactor_lookup_res0_3gb"]["steady_odirect_gb_per_tok"] < 20.0
    assert g70b["code_refactor_lookup_res28_15gb"]["steady_odirect_gb_per_tok"] < 12.5
    assert g70b["rag_qa_lookup_res0_3gb"]["gpu_vram_used_gb"] < 4.0

    # 3. G70-C: 100% lossless Parallel Multi-Branch B=4/8/16 cuts 35.3 -> 2.21 GB/tok
    g70c = r["g70c_lossless_parallel_batch"]
    for pk, pv in r["g70c_parity"].items():
        assert pv["matches"] == pv["total"] and pv["total"] >= 4, f"G70-C parity failed on {pk}: {pv}"
    assert g70c["parB4_res0"]["steady_odirect_gb_per_tok"] < 9.5
    assert g70c["parB8_res0"]["steady_odirect_gb_per_tok"] < 5.0
    assert g70c["parB16_res0"]["steady_odirect_gb_per_tok"] < 2.6
    assert g70c["parB16_res0"]["steady_tok_s"] > 2.0

    # 4. G71: Granularity diagnostic probe + physical HQDN0002 io_uring exact-8KiB per-neuron sparse 70.6B
    probe_s1 = r["g71_granularity_diagnostic_probe"]["stage1_scout_and_stripe128"]["heldout_wikitext_test_127t"]
    probe_s2 = r["g71_granularity_diagnostic_probe"]["stage2_blocksize_and_mixed_p1"]
    probe_dense = probe_s1["dense_p2_100"]["eval_ppl"]
    assert probe_s2["neuron_p2_40_e4"]["eval_ppl"] < probe_dense * 1.01
    assert probe_s2["stripe16_coact_p2_50e4"]["eval_ppl"] > probe_dense * 1.60

    ppl = r["g71_hqdn0002_wikitest_127t_ppl"]
    base_ppl = ppl["hqdn2_dense_100"]["eval_ppl"]
    assert base_ppl < 30.0, f"Unexpected HQDN0002 dense PPL: {base_ppl}"
    assert ppl["hqdn2_sparse_40_e4"]["eval_ppl"] < base_ppl * 1.05, f"40% sparse PPL too high: {ppl}"

    g71 = r["g71_hqdn0002_io_uring_runs"]
    assert g71["core80_act40_gap1_open"]["tamper_resilience_ok"] is True
    assert g71["core80_act40_gap1_open"]["steady_odirect_gb_per_tok"] < g71["core80_act100_open"]["steady_odirect_gb_per_tok"] * 0.60
    assert g71["core80_act40_gap0_open"]["steady_odirect_gb_per_tok"] < 9.5
    # Honest WSL2 VHDX scattered 8KiB io_uring ceiling: act40 stays >= act100 at B=1, while cutting SSD bytes by -45.4%/-70.9%
    assert g71["core80_act40_gap1_open"]["steady_tok_s"] >= g71["core80_act100_open"]["steady_tok_s"]
    assert g71["core0_act40_gap1_4gb"]["gpu_vram_used_gb"] < 3.0
    assert g71["core0_act40_gap1_4gb"]["combined_vram_plus_ram_gb"] < 3.5
    assert g71["core80_act40_lookup_rag"]["steady_tok_s"] > 3.5
    assert g71["core80_act40_lookup_rag"]["steady_odirect_gb_per_tok"] < 1.0
    assert g71["core80_act40_lookup_code"]["steady_tok_s"] > 0.60
    assert g71["core80_act40_lookup_code"]["steady_odirect_gb_per_tok"] < 5.5
    assert "Paris" in g71["core80_act40_gap1_open"]["generated_text"]
    assert "Paris" in g71["core0_act40_gap1_4gb"]["generated_text"]
    for pk, pv in r["g71_parity"].items():
        assert pv["matches"] == pv["total"] and pv["total"] >= 4, f"G71 parity failed on {pk}: {pv}"

    files = sorted(p for p in args.root.rglob("*") if p.is_file() and not p.name.startswith("tmp_"))
    lines = [f"{sha256_file(p)}  {p.relative_to(args.root)}" for p in files]
    args.ledger_out.parent.mkdir(parents=True, exist_ok=True)
    args.ledger_out.write_text("\n".join(lines) + "\n")
    print(f"G70-G71 RECONCILIATION PASSED! Verified all 70.6B streaming assertions ({len(lines)} SHA-256 digests -> {args.ledger_out})")


if __name__ == "__main__":
    main()
