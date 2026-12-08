"""G40: Full 32-layer Mistral-7B end-to-end perplexity proof for Symmetric Mid-Riser 2+2+2+2 + RHT-128.

Scores 6 full-model arms on BOTH:
  - 14 strictly disjoint untouched blind documents (882 targets; zero overlap with G30/G32/G33/G37), and
  - 16 old calibration documents (1,008 targets; direct continuity with G34/G36)

All 6 arms share the exact same non-(gate/up) weights (GGUF Q4_K_M attention + down_proj + shared
embeddings/norms/lm_head), changing ONLY the 64 MLP gate_proj + up_proj matrices across all 32 layers:
  1. bf16_mlp           : unquantized BF16 gate+up (16.000 bpw, exact MLP ceiling)
  2. full_q4km          : native llama.cpp Q4_K gate+up (4.500 bpw, 2,113,929,216 B)
  3. sym_clip_rht_p2    : symmetric mid-riser clipped+RHT-128 p2 (4.125 bpw, 1,937,768,448 B = -8.33% vs Q4_K)
  4. sym_nest_rht_p2    : symmetric mid-riser nested+RHT-128 p2 (4.125 bpw, 1,937,768,448 B, 1 scale across p1..p4)
  5. sym_clip_rht_mix   : Fisher top-16 layers at p2 (4.125 bpw) + bottom-16 at p1 (2.125 bpw)
                          -> exact 3.125 bpw (1,468,006,400 B = -30.56% vs Q4_K, smaller than legacy G03!)
  6. g03_fixed          : legacy HARP-Q mixed 2/3/4-bit baseline (fixed.npy, ~3.20 bpw + 229.5 MB marginal)

Every symmetric codec matrix passes through full bit-packing and unpacking (quantize_symmetric_progressive ->
dequantize(p)) so zero shortcuts exist.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch as t
import torch.nn.functional as F

from harpq.hadamard_rotation import DEFAULT_RHT_SEED
from harpq.integrity import sha256_file as digest
from harpq.sensitivity_allocation import compare_paired_documents
from harpq.symmetric_progressive import quantize_symmetric_progressive
from score_down_swap_probe import (
    CENSUS,
    FIT,
    GG,
    LIB,
    SIZE,
    GgufBank,
    LayerEngine,
    PackSource,
    expand_group,
    load_calibration,
    pinned,
    write_array,
    write_json,
)
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton

G35_GRAD_SECOND = "73ffa3f43322ca232170b0819fd15a76704a16dd51bb45c2593ed90f100ebc1e"
CAL_INPUTS = "3cc4bb6201e2f12c87e490ed4b51bf6e4bca0eb340c9b0423c6207e485894778"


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

    # Authenticate blind 14-doc panel + old 16-doc calibration inputs
    seal = json.loads(pinned(a.panel / "seal.json", a.seal_sha))
    assert seal["admitted"] is True and seal["collisions"] == 0 and len(seal["rows"]) == 14
    ids_blind = np.load(a.panel / "ids.npy", allow_pickle=False)
    assert digest(a.panel / "ids.npy") == seal["ids_sha256"]
    assert ids_blind.shape == (14, 64)

    ids_cal = np.frombuffer(pinned(a.cal_inputs, CAL_INPUTS), dtype="<i8").reshape(32, 64)[:16].copy()
    assert ids_cal.shape == (16, 64)
    ids_all = np.concatenate([ids_blind, ids_cal], axis=0)  # (30, 64): [:14] blind, [14:] cal

    # Freeze Fisher top-16 layers strictly from old-calibration G35 grad_second_448.npy
    g2_path = a.g35 / "grad_second_448.npy"
    assert digest(g2_path) == G35_GRAD_SECOND
    g2 = np.load(g2_path, allow_pickle=False)  # (32, 14)
    layer_scores = g2.sum(axis=1)
    top16_layers = set(np.argsort(-layer_scores)[:16].tolist())
    assert len(top16_layers) == 16

    fit = json.loads(pinned(a.fit / "fit.json", FIT))["arrays"]
    fp = a.fit / "fixed.npy"
    assert digest(fp) == fit["fixed"]
    g03_fixed = np.load(fp, allow_pickle=False)

    rows = json.loads(pinned(a.census, CENSUS))["records"]
    cent, flags = load_calibration(a.learned)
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

    input_ids = t.from_numpy(ids_all[:, :-1].copy()).to(device)
    labels = t.from_numpy(ids_all[:, 1:].copy()).to(device)
    arm_names = (
        "bf16_mlp",
        "full_q4km",
        "sym_clip_rht_p2",
        "sym_nest_rht_p2",
        "sym_clip_rht_mix",
        "g03_fixed",
    )
    total_bytes = {k: 0 for k in arm_names}

    with t.no_grad(), closing(PackSource(a.base, a.learned, rows, device)) as source:
        emb = net.model.embed_tokens(input_ids)
        hiddens = {name: emb.clone() for name in arm_names}

        for i, layer in enumerate(layers):
            family = order[7 * i : 7 * i + 7]
            common_w = {n: bank.tensor(n) for n in family if not n.endswith(("mlp.gate_proj", "mlp.up_proj"))}
            gate, up, _ = family[-3:]

            # Real BF16 gate + up weights
            bf_gate_np = load_bf16(bf16_index[gate + ".weight"], gate + ".weight")
            bf_up_np = load_bf16(bf16_index[up + ".weight"], up + ".weight")
            assert bf_gate_np.shape == (14336, 4096) and bf_up_np.shape == (14336, 4096)
            total_bytes["bf16_mlp"] += 2 * 14336 * 4096 * 2

            # Native GGUF Q4_K gate + up (exact byte count from GGUF tensor spec)
            gguf_gate = bank.tensor(gate)
            gguf_up = bank.tensor(up)
            # Q4_K is 144 bytes per 256 weights -> 33,030,144 B per 14336x4096 matrix
            total_bytes["full_q4km"] += 2 * (14336 * 4096 // 256) * 144

            # Symmetric mid-riser 2+2+2+2 + RHT-128 (full pack + unpack verification)
            q_clip_g = quantize_symmetric_progressive(bf_gate_np, mode="clipped_nested", rotated=True, seed=a.seed)
            q_clip_u = quantize_symmetric_progressive(bf_up_np, mode="clipped_nested", rotated=True, seed=a.seed)
            q_nest_g = quantize_symmetric_progressive(bf_gate_np, mode="nested", rotated=True, seed=a.seed)
            q_nest_u = quantize_symmetric_progressive(bf_up_np, mode="nested", rotated=True, seed=a.seed)

            clip_p2_g = t.from_numpy(q_clip_g.dequantize(2)).to(device)
            clip_p2_u = t.from_numpy(q_clip_u.dequantize(2)).to(device)
            total_bytes["sym_clip_rht_p2"] += q_clip_g.prefix_payload_bytes(2) + q_clip_u.prefix_payload_bytes(2)

            nest_p2_g = t.from_numpy(q_nest_g.dequantize(2)).to(device)
            nest_p2_u = t.from_numpy(q_nest_u.dequantize(2)).to(device)
            total_bytes["sym_nest_rht_p2"] += q_nest_g.prefix_payload_bytes(2) + q_nest_u.prefix_payload_bytes(2)

            if i in top16_layers:
                mix_g, mix_u = clip_p2_g, clip_p2_u
                total_bytes["sym_clip_rht_mix"] += q_clip_g.prefix_payload_bytes(2) + q_clip_u.prefix_payload_bytes(2)
            else:
                mix_g = t.from_numpy(q_clip_g.dequantize(1)).to(device)
                mix_u = t.from_numpy(q_clip_u.dequantize(1)).to(device)
                total_bytes["sym_clip_rht_mix"] += q_clip_g.prefix_payload_bytes(1) + q_clip_u.prefix_payload_bytes(1)

            # Legacy HARP-Q g03_fixed reconstruction
            mu = t.from_numpy(cent[i].copy()).to(device)
            fl = t.from_numpy(flags[i]).to(device)
            g03_g = t.empty((14336, 4096), device=device, dtype=t.float32)
            g03_u = t.empty((14336, 4096), device=device, dtype=t.float32)
            for j in range(14):
                k = 14 * i + j
                up_flag = bool(g03_fixed[i, j])
                p0 = source.get(k, 0)
                if i % 2:
                    if up_flag:
                        w_grp = expand_group(p0, mu, fl, source.get(k, 1))
                        total_bytes["g03_fixed"] += SIZE[0] + SIZE[1]
                    else:
                        w_grp = expand_group(p0, mu, fl)
                        total_bytes["g03_fixed"] += SIZE[0]
                else:
                    p1 = source.get(k, 1)
                    if up_flag:
                        w_grp = expand_group(p0, mu, fl, p1, source.get(k, 2))
                        total_bytes["g03_fixed"] += SIZE[0] + SIZE[1] + SIZE[2]
                    else:
                        w_grp = expand_group(p0, mu, fl, p1)
                        total_bytes["g03_fixed"] += SIZE[0] + SIZE[1]
                sl = slice(j * 1024, (j + 1) * 1024)
                pair = w_grp.reshape(8, 2, 128, 4096).transpose(0, 1).reshape(2, 1024, 4096)
                g03_g[sl].copy_(pair[0])
                g03_u[sl].copy_(pair[1])

            arm_weights = {
                "bf16_mlp": (t.from_numpy(bf_gate_np).to(device), t.from_numpy(bf_up_np).to(device)),
                "full_q4km": (gguf_gate, gguf_up),
                "sym_clip_rht_p2": (clip_p2_g, clip_p2_u),
                "sym_nest_rht_p2": (nest_p2_g, nest_p2_u),
                "sym_clip_rht_mix": (mix_g, mix_u),
                "g03_fixed": (g03_g, g03_u),
            }

            net.model.layers = t.nn.ModuleList([layer])
            layer.self_attn.layer_idx = 0
            for name in arm_names:
                eng.active = dict(common_w)
                eng.active[gate], eng.active[up] = arm_weights[name]
                state.names.clear()
                hiddens[name] = net.model(inputs_embeds=hiddens[name], use_cache=False).last_hidden_state
                assert state.names == family

            del common_w, arm_weights, bf_gate_np, bf_up_np, gguf_gate, gguf_up
            del clip_p2_g, clip_p2_u, nest_p2_g, nest_p2_u, mix_g, mix_u, g03_g, g03_u, eng.active
            print(f"g40 layer {i:02d} done ({time.perf_counter()-t0:.1f}s)", flush=True)

        assert len(bank.audit) == 291
        a.out.mkdir(parents=True, exist_ok=True)
        saved = {}
        losses = {}
        for name in arm_names:
            rows_nll = []
            max_ce = 0.0
            for idx in range(30):
                logits = net.lm_head(norm(hiddens[name][idx])).double()
                truth = labels[idx]
                loss = logits.logsumexp(-1) - logits.gather(1, truth[:, None])[:, 0]
                ce = F.cross_entropy(logits, truth, reduction="none")
                max_ce = max(max_ce, float((loss - ce).abs().max()))
                rows_nll.append(loss.cpu().numpy())
            assert max_ce < 1e-10
            arr = np.stack(rows_nll)
            assert arr.shape == (30, 63) and np.isfinite(arr).all() and arr.min() >= 0
            losses[name] = arr
            p_blind = a.out / f"loss_blind14_{name}.npy"
            p_cal = a.out / f"loss_cal16_{name}.npy"
            write_array(p_blind, arr[:14])
            write_array(p_cal, arr[14:])
            saved[f"loss_blind14_{name}"] = digest(p_blind)
            saved[f"loss_cal16_{name}"] = digest(p_cal)

    summary = {"blind14": {}, "blind14_pos1": {}, "cal16": {}, "cal16_pos1": {}}
    total_weights = 64 * 14336 * 4096
    for split, sl_d, sl_t in (
        ("blind14", slice(0, 14), slice(None)),
        ("blind14_pos1", slice(0, 14), slice(1, None)),
        ("cal16", slice(14, 30), slice(None)),
        ("cal16_pos1", slice(14, 30), slice(1, None)),
    ):
        base_g03 = losses["g03_fixed"][sl_d, sl_t]
        base_q4 = losses["full_q4km"][sl_d, sl_t]
        base_bf = losses["bf16_mlp"][sl_d, sl_t]
        for name in arm_names:
            arr = losses[name][sl_d, sl_t]
            vs_g03 = compare_paired_documents(base_g03, arr)
            vs_q4 = compare_paired_documents(base_q4, arr)
            vs_bf = compare_paired_documents(base_bf, arr)
            summary[split][name] = {
                "gate_up_bytes": total_bytes[name],
                "gate_up_bpw": round(total_bytes[name] * 8.0 / total_weights, 4),
                "mean_nll": float(arr.mean()),
                "ppl": float(np.exp(arr.mean())),
                "vs_g03_dnll": vs_g03["delta_nll"],
                "vs_g03_rel_ppl": vs_g03["relative_ppl"],
                "vs_g03_ci95": vs_g03["ci95"],
                "vs_g03_wins": vs_g03["better_docs"],
                "vs_q4_dnll": vs_q4["delta_nll"],
                "vs_q4_rel_ppl": vs_q4["relative_ppl"],
                "vs_q4_ci95": vs_q4["ci95"],
                "vs_q4_wins": vs_q4["better_docs"],
                "vs_bf16_rel_ppl": vs_bf["relative_ppl"],
            }

    write_json(a.out / "receipt.json", dict(
        arrays=saved,
        summary=summary,
        top16_fisher_layers=sorted(top16_layers),
        total_gate_up_bytes=total_bytes,
        panel_seal=a.seal_sha,
        g35_grad_second=G35_GRAD_SECOND,
        device=str(device),
        threads=a.threads if device.type == "cpu" else None,
        torch=str(t.__version__),
        seed=a.seed,
        elapsed_s=round(time.perf_counter() - t0, 2),
    ))

    for split in ("blind14", "blind14_pos1", "cal16", "cal16_pos1"):
        print(f"\n=== G40 FULL 32-LAYER MISTRAL-7B [{split}] ===")
        print(f"{'arm':18s} {'bpw':>6s} {'gate+up MB':>10s} {'NLL':>8s} {'PPL':>8s} {'vs_G03%':>8s} {'vs_Q4%':>8s} {'vs_BF16%':>9s} {'CI95_vs_Q4':>20s} {'wins_Q4':>7s}")
        for name in arm_names:
            r = summary[split][name]
            ci = f"[{r['vs_q4_ci95'][0]:+.4f},{r['vs_q4_ci95'][1]:+.4f}]" if name != "full_q4km" else "-"
            n_docs = 14 if split.startswith("blind") else 16
            print(
                f"{name:18s} {r['gate_up_bpw']:6.3f} {r['gate_up_bytes']/1e6:10.1f} "
                f"{r['mean_nll']:8.5f} {r['ppl']:8.4f} {100*r['vs_g03_rel_ppl']:+7.2f}% "
                f"{100*r['vs_q4_rel_ppl']:+7.2f}% {100*r['vs_bf16_rel_ppl']:+8.2f}% {ci:>20s} {r['vs_q4_wins']:>2d}/{n_docs}"
            )
    print("\nG40 COMPLETE ->", a.out / "receipt.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--seal-sha", required=True)
    ap.add_argument("--cal-inputs", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--g35", type=Path, required=True)
    ap.add_argument("--census", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--learned", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
