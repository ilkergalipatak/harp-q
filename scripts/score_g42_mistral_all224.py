"""G42: Full 32-layer Mistral-7B ALL-224-LINEAR end-to-end perplexity proof.

Quantizes ALL 224 transformer linear matrices across all 32 layers (Attention q/k/v/o_proj +
MLP gate/up/down_proj = 6,979,321,856 weights, 96.4% of Mistral-7B) from real BF16 weights
through full bit-packing and unpacking, comparing 5 full-model arms on 32 untouched WikiText-2
validation articles (2,016 targets, SHA-pinned validation parquet, zero overlap with train):
  1. full_bf16          : 100% unquantized BF16 across all 224 linear matrices (16.000 bpw)
  2. full_q4km          : native llama.cpp Q4_K_M across all 224 linear matrices (exact GGUF bytes)
  3. sym_nest_rht_p2    : symmetric mid-riser nested 2+2+2+2 + RHT-128 p2 everywhere (4.125 bpw)
  4. sym_clip_rht_p2    : symmetric mid-riser clipped 2+2+2+2 + RHT-128 p2 everywhere (4.125 bpw)
  5. sym_nest_rht_q4tier: single progressive format using p3 (6.125 bpw) on matrices where GGUF
                          Q4_K_M uses Q6_K (6.5625 bpw) and p2 (4.125 bpw) on Q4_K (4.500 bpw)
                          matrices -> strictly smaller than Q4_K_M on EVERY ONE of the 224 matrices!

Shared embeddings, 65 RMSNorms, and lm_head come from the exact same GGUF tensors across all 5 arms.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
from transformers import AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED
from harpq.integrity import sha256_file as digest
from harpq.sensitivity_allocation import compare_paired_documents
from harpq.symmetric_progressive import quantize_symmetric_progressive
from score_down_swap_probe import GG, LIB, GgufBank, LayerEngine, write_array, write_json
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton

VALID_PIN = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
ARMS = (
    "full_bf16",
    "full_q4km",
    "sym_nest_rht_p2",
    "sym_clip_rht_p2",
    "sym_nest_rht_q4tier",
)
TOTAL_LINEAR_WEIGHTS = 32 * (4096 * 4096 * 2 + 1024 * 4096 * 2 + 14336 * 4096 * 3)


def build_validation_panel(val_parquet: Path, tok_dir: Path, count: int = 32, seq_len: int = 64) -> np.ndarray:
    assert digest(val_parquet) == VALID_PIN
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True, trust_remote_code=False)
    texts = pq.read_table(val_parquet, columns=["text"])["text"].to_pylist()
    articles, cur = [], []
    for line in texts:
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            if cur:
                articles.append("\n\n".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        articles.append("\n\n".join(cur))

    windows, seen = [], set()
    for art in articles:
        ids = tok.encode(art, add_special_tokens=False, truncation=False)
        if len(ids) >= seq_len:
            arr = np.asarray(ids[:seq_len], dtype=np.int64)
            h = sha256(arr.tobytes()).hexdigest()
            if h not in seen:
                seen.add(h)
                windows.append(arr)
                if len(windows) == count:
                    break
    assert len(windows) == count
    return np.stack(windows)


def load_bf16_index(model_dir: Path) -> dict[str, Path]:
    index = {}
    for shard in sorted(model_dir.glob("model-*-of-*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                index[k] = shard
    return index


def load_bf16(shard_path: Path, name: str) -> np.ndarray:
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        return f.get_tensor(name).float().numpy()


def run(a):
    t0 = time.perf_counter()
    device = t.device(a.device)
    if device.type == "cpu":
        t.set_num_threads(a.threads)
    else:
        t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = False
    t.use_deterministic_algorithms(True)

    ids = build_validation_panel(a.validation, a.tok_dir, count=32, seq_len=64)
    panel_sha = sha256(ids.tobytes()).hexdigest()
    print(f"G42 Mistral-7B ALL-224 validation panel: 32x64 (2,016 targets), ids_sha={panel_sha[:16]}...", flush=True)

    bank = GgufBank(a.gguf, a.lib, device)
    bf16_index = load_bf16_index(a.model_dir)

    eng = LayerEngine()
    net, state, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")}, eng
    )
    for n in sorted(shared):
        parent, k = n.rsplit(".", 1)
        setattr(net.get_submodule(parent), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()
    layers = list(net.model.layers)
    norm = net.model.norm
    net.model.norm = t.nn.Identity()
    net.model.config.num_hidden_layers = 1

    input_ids = t.from_numpy(ids[:, :-1].copy()).to(device)
    labels = t.from_numpy(ids[:, 1:].copy()).to(device)

    total_bytes = {k: 0 for k in ARMS}
    q6k_names = []
    q4k_count = 0

    with t.no_grad():
        emb = net.model.embed_tokens(input_ids)
        hiddens = {name: emb.clone() for name in ARMS}

        for i, layer in enumerate(layers):
            family = order[7 * i : 7 * i + 7]
            arm_w = {name: {} for name in ARMS}

            for n in family:
                # Exact GGUF tensor + exact disk byte count + Q4_K vs Q6_K check
                wire, shape, _ = bank.spec[n]
                ten = bank.ts[wire]
                kind = ten.tensor_type.name
                assert kind in ("Q4_K", "Q6_K"), f"unexpected gguf kind {kind} for {n}"
                if kind == "Q6_K":
                    q6k_names.append(n)
                else:
                    q4k_count += 1
                total_bytes["full_q4km"] += int(ten.data.nbytes)
                arm_w["full_q4km"][n] = bank.tensor(n)

                # Real BF16 weight
                w_np = load_bf16(bf16_index[n + ".weight"], n + ".weight")
                assert tuple(w_np.shape) == shape
                total_bytes["full_bf16"] += w_np.size * 2
                arm_w["full_bf16"][n] = t.from_numpy(w_np).to(device)

                # Nested symmetric + RHT-128 (stage_count=3 only if Q6_K tier needs p3)
                sc_nest = 3 if kind == "Q6_K" else 2
                q_nest = quantize_symmetric_progressive(
                    w_np, mode="nested", rotated=True, seed=a.seed, stage_count=sc_nest
                )
                w_nest_p2 = t.from_numpy(q_nest.dequantize(2)).to(device)
                total_bytes["sym_nest_rht_p2"] += q_nest.prefix_payload_bytes(2)
                arm_w["sym_nest_rht_p2"][n] = w_nest_p2

                if kind == "Q6_K":
                    arm_w["sym_nest_rht_q4tier"][n] = t.from_numpy(q_nest.dequantize(3)).to(device)
                    total_bytes["sym_nest_rht_q4tier"] += q_nest.prefix_payload_bytes(3)
                else:
                    arm_w["sym_nest_rht_q4tier"][n] = w_nest_p2
                    total_bytes["sym_nest_rht_q4tier"] += q_nest.prefix_payload_bytes(2)

                # Clipped symmetric + RHT-128 (p2 everywhere)
                q_clip = quantize_symmetric_progressive(
                    w_np, mode="clipped_nested", rotated=True, seed=a.seed, stage_count=2
                )
                arm_w["sym_clip_rht_p2"][n] = t.from_numpy(q_clip.dequantize(2)).to(device)
                total_bytes["sym_clip_rht_p2"] += q_clip.prefix_payload_bytes(2)

            net.model.layers = t.nn.ModuleList([layer])
            layer.self_attn.layer_idx = 0
            for name in ARMS:
                eng.active = arm_w[name]
                state.names.clear()
                hiddens[name] = net.model(inputs_embeds=hiddens[name], use_cache=False).last_hidden_state
                assert state.names == family
            del arm_w, eng.active
            print(f"g42 all224 layer {i:02d} done ({time.perf_counter()-t0:.1f}s)", flush=True)

        assert len(bank.audit) == 291
        assert q4k_count + len(q6k_names) == 224
        a.out.mkdir(parents=True, exist_ok=True)
        write_array(a.out / "panel_ids.npy", ids)
        saved = {"panel_ids": digest(a.out / "panel_ids.npy")}
        losses = {}
        for name in ARMS:
            rows_nll = []
            max_ce = 0.0
            for idx in range(32):
                logits = net.lm_head(norm(hiddens[name][idx])).double()
                truth = labels[idx]
                loss = logits.logsumexp(-1) - logits.gather(1, truth[:, None])[:, 0]
                ce = F.cross_entropy(logits, truth, reduction="none")
                max_ce = max(max_ce, float((loss - ce).abs().max()))
                rows_nll.append(loss.cpu().numpy())
            assert max_ce < 1e-10
            arr = np.stack(rows_nll)
            assert arr.shape == (32, 63) and np.isfinite(arr).all() and arr.min() >= 0
            losses[name] = arr
            p = a.out / f"loss_{name}.npy"
            write_array(p, arr)
            saved[f"loss_{name}"] = digest(p)

    summary = {"all63": {}, "pos1": {}}
    for split, sl in (("all63", slice(None)), ("pos1", slice(1, None))):
        base_bf = losses["full_bf16"][:, sl]
        base_q4 = losses["full_q4km"][:, sl]
        for name in ARMS:
            arr = losses[name][:, sl]
            vs_bf = compare_paired_documents(base_bf, arr)
            vs_q4 = compare_paired_documents(base_q4, arr)
            summary[split][name] = {
                "linear_bytes": total_bytes[name],
                "linear_bpw": round(total_bytes[name] * 8.0 / TOTAL_LINEAR_WEIGHTS, 4),
                "vs_q4_bytes_pct": round((total_bytes[name] - total_bytes["full_q4km"]) / total_bytes["full_q4km"] * 100.0, 2),
                "mean_nll": float(arr.mean()),
                "ppl": float(np.exp(arr.mean())),
                "vs_bf16_rel_ppl": vs_bf["relative_ppl"],
                "vs_bf16_ci95": vs_bf["ci95"],
                "vs_q4_dnll": vs_q4["delta_nll"],
                "vs_q4_rel_ppl": vs_q4["relative_ppl"],
                "vs_q4_ci95": vs_q4["ci95"],
                "vs_q4_wins": vs_q4["better_docs"],
            }

    write_json(a.out / "receipt.json", dict(
        model="Mistral-7B-v0.1 (ALL 224 linear matrices)",
        linear_matrices=224,
        gguf_q4k_linear_count=q4k_count,
        gguf_q6k_linear_count=len(q6k_names),
        gguf_q6k_linear_names=q6k_names,
        total_linear_weights=TOTAL_LINEAR_WEIGHTS,
        total_linear_bytes=total_bytes,
        validation_parquet_sha=VALID_PIN,
        panel_ids_sha=panel_sha,
        arrays=saved,
        summary=summary,
        gguf=GG,
        native_lib=LIB,
        seed=a.seed,
        device=str(device),
        threads=a.threads if device.type == "cpu" else None,
        torch=str(t.__version__),
        elapsed_s=round(time.perf_counter() - t0, 2),
    ))

    for split in ("all63", "pos1"):
        print(f"\n=== G42 MISTRAL-7B ALL-224 LINEAR MATRICES [{split}] (32 validation docs, 2,016 targets) ===")
        print(f"{'arm':20s} {'bpw':>6s} {'MB':>8s} {'dBytes':>7s} {'PPL':>8s} {'vs_BF16%':>9s} {'vs_Q4%':>8s} {'CI95_vs_Q4':>19s} {'wQ4':>6s}")
        for name in ARMS:
            r = summary[split][name]
            ci = f"[{r['vs_q4_ci95'][0]:+.4f},{r['vs_q4_ci95'][1]:+.4f}]" if name != "full_q4km" else "-"
            print(
                f"{name:20s} {r['linear_bpw']:6.3f} {r['linear_bytes']/1e6:8.1f} {r['vs_q4_bytes_pct']:+6.2f}% "
                f"{r['ppl']:8.4f} {100*r['vs_bf16_rel_ppl']:+8.2f}% {100*r['vs_q4_rel_ppl']:+7.2f}% {ci:>19s} {r['vs_q4_wins']:>2d}/32"
            )
    print("\nG42 COMPLETE ->", a.out / "receipt.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
