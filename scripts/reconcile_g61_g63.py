"""Independent Mac reconciliation & SHA-256 ledger generator for G61, G62, and G63 evidence.

Independently recomputes every headline metric from raw .npy loss arrays, per-question prediction JSONs,
and raw decode sample lists, verifying < 1e-9 / exact parity against remote GPU receipts, and computes
paired McNemar exact two-sided p-values on the 800-question zero-shot reasoning benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mcnemar_exact_p(correct_a: list[bool], correct_b: list[bool]) -> dict:
    assert len(correct_a) == len(correct_b)
    n10 = sum(1 for a, b in zip(correct_a, correct_b) if a and not b)
    n01 = sum(1 for a, b in zip(correct_a, correct_b) if not a and b)
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
        p = min(1.0, 2.0 * tail)
    return {"a_only_wins": n10, "b_only_wins": n01, "discordant": n, "p_exact_two_sided": round(p, 5)}


def verify_preds(preds_path: Path, expected_summary: dict) -> dict[str, list[bool]]:
    preds = json.loads(preds_path.read_text())
    flags_by_task: dict[str, list[bool]] = {}
    primaries = []
    for tname in ("arc_easy", "arc_challenge", "boolq", "hellaswag"):
        rows = preds[tname]
        use_norm = tname in ("arc_easy", "arc_challenge", "hellaswag")
        key = "pred_norm" if use_norm else "pred_raw"
        flags = [int(r[key]) == int(r["gold"]) for r in rows]
        acc_raw = sum(int(r["pred_raw"]) == int(r["gold"]) for r in rows) / len(rows)
        acc_norm = sum(int(r["pred_norm"]) == int(r["gold"]) for r in rows) / len(rows)
        primary = acc_norm if use_norm else acc_raw
        assert abs(round(acc_raw, 4) - expected_summary[tname]["acc"]) < 1e-9, f"acc mismatch {preds_path} {tname}"
        assert abs(round(acc_norm, 4) - expected_summary[tname]["acc_norm"]) < 1e-9, f"acc_norm mismatch {preds_path} {tname}"
        assert abs(round(primary, 4) - expected_summary[tname]["primary_score"]) < 1e-9
        flags_by_task[tname] = flags
        primaries.append(primary)
    macro = round(float(np.mean(primaries)), 4)
    assert abs(macro - expected_summary["macro_avg_4task"]) < 1e-9, f"macro mismatch {preds_path}"
    return flags_by_task


def reconcile_g61(g61_dir: Path) -> dict:
    r = json.loads((g61_dir / "receipt_g61.json").read_text())
    assert r["host_nvidia_smi_exclusive_verified"] is True
    flags = {}
    for model_key, summary in r["part_a_zeroshot_800q"].items():
        flags[model_key] = verify_preds(g61_dir / f"g61_preds_{model_key}.json", summary)

    # Pooled 800-question paired McNemar vs BF16 and vs GGUF Q4_K_M
    def flat(d: dict[str, list[bool]]) -> list[bool]:
        return d["arc_easy"] + d["arc_challenge"] + d["boolq"] + d["hellaswag"]

    bf_flat = flat(flags["bf16"])
    q4_flat = flat(flags["gguf_q4_k_m"])
    mcnemar = {}
    for k in flags:
        kf = flat(flags[k])
        mcnemar[k] = {
            "total_correct_800": sum(kf),
            "vs_bf16": mcnemar_exact_p(kf, bf_flat),
            "vs_gguf_q4_k_m": mcnemar_exact_p(kf, q4_flat),
        }

    # Verify passkey trial counts
    for k, pk in r["part_b_passkey_512_4096"].items():
        hits = sum(1 for tr in pk["trials"] if tr["exact_match"])
        assert hits == pk["total_hits"] and len(pk["trials"]) == 20

    # Verify depth scaling medians from raw samples
    for d_str, rec in r["part_c_depth_scaling"]["llama_q4km_fa1"].items():
        assert abs(round(float(np.median(rec["samples_ts"])), 2) - rec["median_ts"]) < 1e-9
    for d_str, drec in r["part_c_depth_scaling"]["harpq_p3_lmhead"].items():
        for tier, trec in drec["tiers"].items():
            assert abs(round(float(np.median(trec["samples_ts"])), 2) - trec["median_ts"]) < 1e-9

    return {"verified": True, "mcnemar_800q": mcnemar}


def reconcile_g62(g62_dir: Path) -> dict:
    r = json.loads((g62_dir / "receipt_g62.json").read_text())
    assert r["telemetry"]["start"]["exclusive_idle"] is True
    assert r["telemetry"]["end"]["utilization_gpu_pct"] == 0
    assert r["telemetry"]["end"]["memory_used_mib"] <= 768
    assert len(r["telemetry"]["end"]["other_compute_apps"]) <= 1  # own in-process PyTorch CUDA context before exit

    # Recompute WikiText-2 TEST NLL/PPL directly from raw .npy arrays
    bf_arr = np.load(g62_dir / "qwen25_3b_loss_bf16.npy", allow_pickle=False)
    assert bf_arr.shape == (16, 511)
    assert abs(float(bf_arr.mean()) - r["bf16_wikitest_16x512"]["all511_nll"]) < 1e-12
    assert abs(float(np.exp(bf_arr.mean())) - r["bf16_wikitest_16x512"]["all511_ppl"]) < 1e-10

    for st_key, st_rec in r["streaming_stages_wikitest_16x512"].items():
        mode = st_rec["mode"]
        arr = np.load(g62_dir / f"qwen25_3b_loss_{mode}.npy", allow_pickle=False)
        assert arr.shape == (16, 511)
        assert abs(float(arr.mean()) - st_rec["all511_nll"]) < 1e-12
        assert abs(float(np.exp(arr.mean())) - st_rec["all511_ppl"]) < 1e-10

    # Recompute 800-Q zero-shot accuracy + McNemar vs BF16
    flags = {}
    for k, fname in (("bf16", "g62_preds_bf16.json"), ("harpq_p2", "g62_preds_p2.json"), ("harpq_q4_equal_attn", "g62_preds_q4_equal_attn.json"), ("harpq_p3", "g62_preds_p3.json")):
        flags[k] = verify_preds(g62_dir / fname, r["zeroshot_800q"][k])

    def flat(d): return d["arc_easy"] + d["arc_challenge"] + d["boolq"] + d["hellaswag"]
    bf_flat = flat(flags["bf16"])
    mcnemar = {k: {"total_correct_800": sum(flat(v)), "vs_bf16": mcnemar_exact_p(flat(v), bf_flat)} for k, v in flags.items()}

    # Verify CUDA Graph medians from raw samples
    for sname, srec in r["exclusive_cuda_graph_decode_tg64_d16"].items():
        assert abs(round(float(np.median(srec["samples_ts"])), 2) - srec["median_ts"]) < 1e-9

    return {"verified": True, "mcnemar_800q": mcnemar}


def reconcile_g63(g63_dir: Path) -> dict:
    r = json.loads((g63_dir / "receipt_g63.json").read_text())
    assert r["host_nvidia_smi_exclusive_verified"] is True
    out = {"verified": True}

    if "part_a_qwen3_17b_triple_head_to_head" in r:
        pa = r["part_a_qwen3_17b_triple_head_to_head"]
        bf_arr = np.load(g63_dir / "qwen3_17b_loss_bf16.npy", allow_pickle=False)
        assert bf_arr.shape == (16, 511)
        assert abs(float(bf_arr.mean()) - pa["wikitest_16x512"]["bf16"]["all511_nll"]) < 1e-12
        for tier, trec in pa["wikitest_16x512"]["harpq"].items():
            arr = np.load(g63_dir / f"qwen3_17b_loss_{tier}.npy", allow_pickle=False)
            assert abs(float(arr.mean()) - trec["all511_nll"]) < 1e-12
        col = pa["wikitest_16x512"]["colibri_q4_k_m"]
        assert abs(float(np.mean(col["doc_nlls"])) - col["mean_nll"]) < 1e-9
        assert abs(float(np.exp(col["mean_nll"])) - col["ppl"]) < 1e-9

        flags = {}
        for k, fname in (("bf16", "g63_qwen3_17b_preds_bf16.json"), ("harpq_p2", "g63_qwen3_17b_preds_p2.json"), ("harpq_q4_equal_attn", "g63_qwen3_17b_preds_q4_equal_attn.json"), ("harpq_p3", "g63_qwen3_17b_preds_p3.json")):
            flags[k] = verify_preds(g63_dir / fname, pa["zeroshot_800q"][k])
        def flat(d): return d["arc_easy"] + d["arc_challenge"] + d["boolq"] + d["hellaswag"]
        bf_flat = flat(flags["bf16"])
        out["qwen3_17b_mcnemar_800q"] = {k: {"total_correct_800": sum(flat(v)), "vs_bf16": mcnemar_exact_p(flat(v), bf_flat)} for k, v in flags.items()}

        # Verify decode sample medians
        for vname, vrec in pa["decode_tg64_d16"]["harpq"].items():
            for tname, trec in vrec["tiers"].items():
                assert abs(round(float(np.median(trec["samples_ts"])), 2) - trec["median_ts"]) < 1e-9
        cdec = pa["decode_tg64_d16"]["colibri_qwen36_cuda"]
        if cdec.get("ok"):
            assert abs(round(float(np.median(cdec["samples_ts"])), 2) - cdec["median_ts"]) < 1e-9

    if "part_b_colibri_large_models_8b_30b_35b" in r:
        for mname, mrec in r["part_b_colibri_large_models_8b_30b_35b"].items():
            if mrec.get("skipped"):
                continue
            cdec = mrec["colibri_qwen36_cuda"]
            if cdec.get("ok"):
                assert abs(round(float(np.median(cdec["samples_ts"])), 2) - cdec["median_ts"]) < 1e-9

    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--g61-dir", type=Path, required=True)
    p.add_argument("--g62-dir", type=Path, required=True)
    p.add_argument("--g63-dir", type=Path, required=True)
    p.add_argument("--ledger-out", type=Path, required=True)
    p.add_argument("--summary-out", type=Path, required=True)
    a = p.parse_args()

    res = {
        "g61": reconcile_g61(a.g61_dir),
        "g62": reconcile_g62(a.g62_dir),
        "g63": reconcile_g63(a.g63_dir),
    }

    lines = []
    for label, d in (("g61", a.g61_dir), ("g62", a.g62_dir), ("g63", a.g63_dir)):
        for f in sorted(d.rglob("*")):
            if f.is_file():
                rel = f.relative_to(d)
                lines.append(f"{sha256_file(f)}  {label}/{rel.as_posix()}")
    a.ledger_out.parent.mkdir(parents=True, exist_ok=True)
    a.ledger_out.write_text("\n".join(lines) + "\n")
    a.summary_out.write_text(json.dumps(res, indent=2, sort_keys=True))
    print(f"ALL G61 + G62 + G63 INDEPENDENT MAC RECONCILIATION PASSED ({len(lines)} hashed artifacts)!")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
