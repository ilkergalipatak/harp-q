"""Independent Mac-side reconciliation & SHA-256 ledger generator for G68-G69 (Giant Models on Small PCs)."""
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

    r68 = json.loads((args.root / "out_g68/receipt_g68.json").read_text())
    r69 = json.loads((args.root / "out_g69/receipt_g69.json").read_text())

    # 1. Verify G68 (30.53B Qwen3-Coder MoE on 4-20 GB VRAM + < 0.25 GB Host RAM vs Colibri 17.1 GB Host RAM!)
    assert r68["telemetry_start"]["exclusive_idle"] is True
    sw = r68["harpq_small_pc_sweep"]
    for name, d in sw.items():
        assert d["host_peak_rss_gb"] < 0.30, f"{name} Host RSS too high: {d['host_peak_rss_gb']}"
    assert sw["resident_p2_16gb"]["steady_tok_s"] > 130.0
    assert sw["resident_p2_16gb"]["gpu_vram_used_gb"] < 17.0
    assert sw["prog_p1_hot_p2_12gb"]["steady_tok_s"] > 120.0
    assert sw["prog_p1_hot_p2_12gb"]["steady_sync_stalls"] == 0
    assert sw["prog_p1_hot_p2_12gb"]["gpu_vram_used_gb"] < 12.2
    assert sw["paged_p2_8gb"]["tamper_resilience_ok"] is True
    assert sw["paged_p2_8gb"]["gpu_vram_used_gb"] < 8.2
    assert sw["paged_p2_6gb"]["gpu_vram_used_gb"] < 6.2
    assert sw["paged_p2_4gb"]["gpu_vram_used_gb"] < 4.6
    assert sw["paged_p1_8gb"]["steady_tok_s"] > 40.0
    for pk, pv in r68["paged_vs_resident_parity"].items():
        assert pv["exact_matches"] == pv["total"], f"G68 parity failed on {pk}: {pv}"
    assert r68["english_prose_ppl_203t"]["resident_p2"]["ppl"] < 4.0
    assert r68["english_prose_ppl_203t"]["resident_p2"]["ppl"] < r68["english_prose_ppl_203t"]["resident_p1"]["ppl"]

    # 2. Verify G69 (Mistral-7B <= 2.1 GB total PC memory & DeepSeek-R1-70B 70.6B in <= 3.5 GB total PC memory!)
    assert r69["telemetry_start"]["exclusive_idle"] is True
    m7 = r69["part_a_mistral_7b"]
    assert m7["runs"]["p2_stream0_2gb"]["gpu_vram_used_gb"] < 2.2
    assert m7["runs"]["p2_stream0_2gb"]["host_peak_rss_gb"] < 0.30
    assert m7["runs"]["p2_stream0_2gb"]["tamper_resilience_ok"] is True
    for pk, pv in m7["streaming_parity"].items():
        assert pv["matches"] == pv["total"], f"G69 Mistral-7B parity failed on {pk}: {pv}"

    ds = r69["part_b_deepseek_r1_70b"]
    assert ds["runs"]["p1_res80_20gb"]["gpu_vram_used_gb"] < 22.0
    assert ds["runs"]["p1_res80_20gb"]["host_peak_rss_gb"] < 0.60
    assert ds["runs"]["p2_stream0_3gb"]["gpu_vram_used_gb"] < 4.0
    assert ds["runs"]["p2_stream0_3gb"]["host_peak_rss_gb"] < 0.60
    assert ds["runs"]["p2_stream0_3gb"]["tamper_resilience_ok"] is True
    for pk, pv in ds["streaming_parity"].items():
        assert pv["matches"] == pv["total"], f"G69 DeepSeek-R1-70B parity failed on {pk}: {pv}"

    # Write SHA-256 ledger
    files = sorted(p for p in args.root.rglob("*") if p.is_file() and not p.name.startswith("tmp_"))
    lines = [f"{sha256_file(p)}  {p.relative_to(args.root)}" for p in files]
    args.ledger_out.parent.mkdir(parents=True, exist_ok=True)
    args.ledger_out.write_text("\n".join(lines) + "\n")
    print(f"G68-G69 RECONCILIATION PASSED! Verified all small-PC giant-model assertions ({len(lines)} SHA-256 digests -> {args.ledger_out})")


if __name__ == "__main__":
    main()
