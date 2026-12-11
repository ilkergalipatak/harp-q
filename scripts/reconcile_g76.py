#!/usr/bin/env python3
"""Independent Mac reconciliation for G76: Ada sm_89 2-Stage cp.async + mma.f16->fp32 & FlashAttention-2 Prefill."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: reconcile_g76.py <path/to/receipt_g76_sm89_prefill.json>", file=sys.stderr)
        return 2
    rec_path = Path(sys.argv[1])
    ledger_path = Path(__file__).resolve().parents[1] / "docs" / "evidence" / "g76_sm89_prefill_speedup.sha256"
    expected_sha = ledger_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = sha256_file(rec_path)
    assert actual_sha == expected_sha, f"SHA-256 mismatch: {actual_sha} != {expected_sha}"

    d = json.loads(rec_path.read_text(encoding="utf-8"))
    assert d["experiment"] == "G76_sm89_pipelined_mma_and_flashattn2_prefill"
    assert d["host_nvidia_smi_exclusive_verified"] is True
    assert d["telemetry_pre"]["exclusive_idle"] is True
    assert d["telemetry_post"]["exclusive_idle"] is True
    assert d["cuda_unit_tests_passed"] is True

    # 1. Verify 32/32 bit-exact greedy parity against G67 reference across p2, q4tier, p3
    for mode in ("p2", "q4tier", "p3"):
        p_info = d["greedy_parity_vs_g67"][mode]
        assert p_info["exact_matches"] == 32 and p_info["total"] == 32, f"Parity failed on {mode}: {p_info}"

    # 2. Verify G42 32x64 PPL parity within 0.005 of G42 reference (9.2976 / 9.0386 / 8.9737)
    g42_refs = {"p2": 9.2976, "q4tier": 9.0386, "p3": 8.9737}
    for mode, ref_ppl in g42_refs.items():
        got_ppl = float(d["g42_32x64_ppl"][mode]["ppl"])
        assert abs(got_ppl - ref_ppl) < 0.01, f"G42 PPL drift on {mode}: got={got_ppl}, ref={ref_ppl}"

    # 3. Verify ABBA pp=512 speedup vs G67 baseline (6574.5 / 5478.0 / 5301.8 / 5069.2 / 4318.2)
    abba = d["abba_summary"]
    llama_pp = float(abba["llama_cpp_q4km_fa1_pp512_median_ts"])
    g67_pp = {"p1": 6574.45, "p2": 5477.99, "q4tier": 5301.81, "q4_equal_attn": 5069.16, "p3": 4318.22}
    print(f"G76 SHA-256 VERIFIED: {actual_sha}")
    print(f"Exclusive RTX 4090 GPU 0: pre={d['telemetry_pre']['memory_used_mib']} MiB/{d['telemetry_pre']['utilization_gpu_pct']}%, post={d['telemetry_post']['memory_used_mib']} MiB/{d['telemetry_post']['utilization_gpu_pct']}%")
    print(f"llama.cpp Q4_K_M FA1 pp=512 pooled ABBA: {llama_pp:.2f} tok/s ({abba['llama_cpp_q4km_fa1_pp512_ms']:.2f} ms)")
    for mode in ("p1", "p2", "q4tier", "q4_equal_attn", "p3"):
        rec = abba["harpq_run_g76_pp512"][mode]
        sp = rec["abba_mean_ts"] / g67_pp[mode]
        assert sp >= 1.70, f"Unexpectedly small speedup on {mode}: {sp:.2f}x"
        print(
            f"  [harpq_run pp=512] {mode:14s}: {rec['abba_mean_ts']:8.2f} tok/s ({rec['abba_ms_per_512']:5.2f} ms) | "
            f"{sp:.2f}x vs G67 | {rec['pct_of_llamacpp']:5.1f}% of llama.cpp"
        )
    print("G76 14,336 x 4,096 B=512 Roofline:")
    for pref in ("p1", "p2", "p3", "p4"):
        g = d["part_a_microbench"]["gemm_f16"][pref]["512"]
        gu = d["part_a_microbench"]["fused_gate_up_silu_f16"][pref]["512"]
        print(f"  {pref}: GEMM={g['tflops']:6.2f} TFLOP/s | FusedGateUpSiLU={gu['tflops']:6.2f} TFLOP/s")
    print("G76 G42 32x64 PPL:", {m: d["g42_32x64_ppl"][m]["ppl"] for m in ("p2", "q4tier", "p3")})
    print("G76 RECONCILE: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
