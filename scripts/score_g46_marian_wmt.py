"""G46: Third-architecture Encoder-Decoder proof on MarianMT (opus-mt-en-de) WMT24++ en->de.

Quantizes ALL 96 encoder + decoder linear layers (6 encoder layers x 6 + 6 decoder layers x 10 =
44,040,192 parameters; every shape is 512x512, 2048x512, or 512x2048 — exact multiples of 128x128)
through full bit-packing/unpacking, keeping embeddings, layer norms, and lm_head identical in FP32.

Evaluates 7 arms on 128 real WMT24++ en->de_DE translation segments (canary/bad_source excluded):
  - Teacher-forced target token NLL & PPL across all target tokens
  - Real greedy translation generation + corpus chrF2 (harpq.wmt_chrf) with paired document bootstrap
  - Exact greedy output match rate vs fp32_ref
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch as t
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_forward, rht128_inverse
from harpq.integrity import sha256_file as digest
from harpq.quantization import dequantize_prefix, quantize_progressive
from harpq.symmetric_progressive import quantize_symmetric_progressive
from harpq.wmt_chrf import paired_chrf, score as chrf_score, stats as chrf_stats

WMT_PIN = "5f9e403833ccb3cbab90c9247cd9617ab6744060dc72cfcc7b470ea82d19bd05"
ARMS = (
    "fp32_ref",
    "legacy_p2",
    "rtn4_plain",
    "rtn4_rht128",
    "sym_nest_rht_p2",
    "sym_clip_rht_p2",
    "sym_nest_rht_p3",
)


def symmetric_rtn4(w: np.ndarray, group_size: int = 128) -> np.ndarray:
    rows, cols = w.shape
    assert cols % group_size == 0
    g = w.reshape(rows, cols // group_size, group_size)
    max_abs = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = (max_abs / 7.0).astype(np.float16).astype(np.float32)
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint(g / safe), -7, 7)
    return (q * scale).reshape(rows, cols).astype(np.float32)


def load_wmt_segments(path: Path, count: int = 128) -> list[dict]:
    assert digest(path) == WMT_PIN
    segs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("is_bad_source") or rec.get("domain") == "canary":
            continue
        src = rec.get("source", "").strip()
        tgt = rec.get("target", "").strip()
        if src and tgt:
            segs.append({"doc": rec["document_id"], "src": src, "tgt": tgt})
            if len(segs) == count:
                break
    assert len(segs) == count
    return segs


def quantize_weight(w: np.ndarray, arm: str, seed: int) -> tuple[np.ndarray, int]:
    rows, cols = w.shape
    assert rows % 128 == 0 and cols % 128 == 0
    n_elem = w.size
    n_groups = n_elem // 128
    if arm == "fp32_ref":
        return w.astype(np.float32), n_elem * 4
    if arm == "legacy_p2":
        q = quantize_progressive(w, stage_count=2)
        pbytes = sum(len(s.packed_codes) + int(s.scales.nbytes) for s in q.stages)
        return dequantize_prefix(q, 2), pbytes
    if arm == "rtn4_plain":
        return symmetric_rtn4(w), n_elem // 2 + n_groups * 2
    if arm == "rtn4_rht128":
        w_rot = rht128_forward(w, seed=seed).astype(np.float32)
        q_rot = symmetric_rtn4(w_rot)
        return rht128_inverse(q_rot, cols, seed=seed).astype(np.float32), n_elem // 2 + n_groups * 2
    if arm == "sym_nest_rht_p2":
        q = quantize_symmetric_progressive(w, mode="nested", rotated=True, seed=seed, stage_count=2)
        return q.dequantize(2), q.prefix_payload_bytes(2)
    if arm == "sym_clip_rht_p2":
        q = quantize_symmetric_progressive(w, mode="clipped_nested", rotated=True, seed=seed, stage_count=2)
        return q.dequantize(2), q.prefix_payload_bytes(2)
    if arm == "sym_nest_rht_p3":
        q = quantize_symmetric_progressive(w, mode="nested", rotated=True, seed=seed, stage_count=3)
        return q.dequantize(3), q.prefix_payload_bytes(3)
    raise ValueError(arm)


def target_linear_modules(model) -> list[tuple[str, t.nn.Linear]]:
    mods = []
    for name, mod in model.named_modules():
        if isinstance(mod, t.nn.Linear) and (".encoder.layers." in name or ".decoder.layers." in name):
            mods.append((name, mod))
    return mods


def run(a):
    t0 = time.perf_counter()
    t.set_num_threads(a.threads)
    t.use_deterministic_algorithms(True)

    segs = load_wmt_segments(a.wmt, count=a.count)
    docs = [s["doc"] for s in segs]
    sources = [s["src"] for s in segs]
    targets = [s["tgt"] for s in segs]
    unique_docs = len(set(docs))
    print(f"G46 MarianMT (opus-mt-en-de): {len(segs)} WMT24++ en->de segments across {unique_docs} documents", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_dir, local_files_only=True, torch_dtype=t.float32)
    model.eval()

    linears = target_linear_modules(model)
    assert len(linears) == 96, f"expected 96 encoder+decoder linear modules, got {len(linears)}"
    orig_weights = {name: mod.weight.detach().cpu().numpy().copy() for name, mod in linears}
    total_weights = sum(w.size for w in orig_weights.values())

    # Pre-tokenize batches (batch_size=16 for fast deterministic scoring + greedy generation)
    src_enc = tok(sources, return_tensors="pt", padding=True, truncation=True, max_length=128)
    tgt_enc = tok(text_target=targets, return_tensors="pt", padding=True, truncation=True, max_length=128)
    labels_all = tgt_enc["input_ids"].clone()
    labels_all[labels_all == tok.pad_token_id] = -100

    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    stats_by_arm = {}
    hyps_by_arm = {}
    saved = {}

    for arm in ARMS:
        t_arm = time.perf_counter()
        total_b = 0
        with t.no_grad():
            for name, mod in linears:
                wq, nb = quantize_weight(orig_weights[name], arm, a.seed)
                total_b += nb
                mod.weight.copy_(t.from_numpy(wq))

        # 1. Teacher-forced NLL across all target tokens
        nll_sum = 0.0
        tok_count = 0
        seg_nlls = []
        seg_toks = []
        hyps = []
        bs = 16
        with t.no_grad():
            for start in range(0, len(segs), bs):
                end = min(start + bs, len(segs))
                inp_ids = src_enc["input_ids"][start:end]
                attn = src_enc["attention_mask"][start:end]
                lbl = labels_all[start:end]
                out = model(input_ids=inp_ids, attention_mask=attn, labels=lbl)
                logits = out.logits.double()
                loss_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    lbl.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape(end - start, -1)
                mask = (lbl != -100)
                for row_i in range(end - start):
                    m = mask[row_i]
                    cnt = int(m.sum())
                    val = float(loss_tok[row_i][m].sum())
                    nll_sum += val
                    tok_count += cnt
                    seg_nlls.append(val)
                    seg_toks.append(cnt)

                # 2. Real greedy translation generation (num_beams=1, do_sample=False)
                gen = model.generate(
                    input_ids=inp_ids,
                    attention_mask=attn,
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=96,
                )
                hyps.extend(tok.batch_decode(gen, skip_special_tokens=True))

        mean_nll = nll_sum / tok_count
        ppl = float(np.exp(mean_nll))
        cstats = np.stack([chrf_stats(h, r) for h, r in zip(hyps, targets)], axis=0)  # (N, 6, 3)
        cscore = float(chrf_score(cstats.sum(0)))
        stats_by_arm[arm] = cstats
        hyps_by_arm[arm] = hyps

        np.save(a.out / f"chrf_stats_{arm}.npy", cstats, allow_pickle=False)
        np.save(a.out / f"seg_nll_{arm}.npy", np.asarray(seg_nlls, dtype=np.float64), allow_pickle=False)
        saved[f"chrf_stats_{arm}"] = digest(a.out / f"chrf_stats_{arm}.npy")
        saved[f"seg_nll_{arm}"] = digest(a.out / f"seg_nll_{arm}.npy")

        results[arm] = {
            "linear_bytes": total_b,
            "linear_bpw": round(total_b * 8.0 / total_weights, 4),
            "target_tokens": tok_count,
            "mean_nll": mean_nll,
            "ppl": ppl,
            "corpus_chrf2": cscore,
            "elapsed_s": round(time.perf_counter() - t_arm, 2),
        }
        print(
            f"G46 arm {arm:16s} [{results[arm]['elapsed_s']:4.1f}s] | {results[arm]['linear_bpw']:6.3f} bpw | "
            f"NLL={mean_nll:.5f} | PPL={ppl:.4f} | chrF2={cscore:.2f}",
            flush=True,
        )

    # Paired chrF2 comparisons vs fp32_ref, legacy_p2, rtn4_plain, rtn4_rht128
    ref_hyps = hyps_by_arm["fp32_ref"]
    for arm in ARMS:
        r = results[arm]
        r["exact_match_vs_fp32"] = round(sum(h == rh for h, rh in zip(hyps_by_arm[arm], ref_hyps)) / len(ref_hyps), 4)
        r["vs_fp32_chrf"] = paired_chrf(docs, stats_by_arm[arm], stats_by_arm["fp32_ref"])
        r["vs_legacy_chrf"] = paired_chrf(docs, stats_by_arm[arm], stats_by_arm["legacy_p2"])
        r["vs_rtn4_chrf"] = paired_chrf(docs, stats_by_arm[arm], stats_by_arm["rtn4_plain"])
        r["vs_rtn4_rht_chrf"] = paired_chrf(docs, stats_by_arm[arm], stats_by_arm["rtn4_rht128"])
        r["vs_fp32_rel_ppl"] = float(r["ppl"] / results["fp32_ref"]["ppl"] - 1.0)
        r["vs_rtn4_rel_ppl"] = float(r["ppl"] / results["rtn4_plain"]["ppl"] - 1.0)

    receipt = dict(
        model="Helsinki-NLP/opus-mt-en-de (MarianMT, 96 encoder+decoder linear layers)",
        wmt_sha256=WMT_PIN,
        segments=len(segs),
        documents=unique_docs,
        total_linear_weights=total_weights,
        seed=a.seed,
        arrays=saved,
        results=results,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))

    print("\n=== G46 MARIAN ENCODER-DECODER (ALL 96 LINEAR LAYERS, 128 WMT24++ EN->DE) ===")
    print(f"{'arm':16s} {'bpw':>6s} {'MB':>6s} {'PPL':>7s} {'vs_FP32%':>9s} {'vs_RTN4%':>9s} {'chrF2':>7s} {'dChrF_RTN4':>11s} {'dChrF_leg':>10s} {'exactFP32':>9s}")
    for arm in ARMS:
        r = results[arm]
        print(
            f"{arm:16s} {r['linear_bpw']:6.3f} {r['linear_bytes']/1e6:6.2f} {r['ppl']:7.4f} "
            f"{100*r['vs_fp32_rel_ppl']:+8.2f}% {100*r['vs_rtn4_rel_ppl']:+8.2f}% {r['corpus_chrf2']:7.2f} "
            f"{r['vs_rtn4_chrf']['difference']:+10.2f} {r['vs_legacy_chrf']['difference']:+9.2f} {100*r['exact_match_vs_fp32']:8.1f}%"
        )
    print("\nG46 COMPLETE ->", a.out / "receipt.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--wmt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    ap.add_argument("--threads", type=int, default=16)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
