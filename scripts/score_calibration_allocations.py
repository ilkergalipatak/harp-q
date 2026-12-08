"""G36 calibration-only screen: compare equal-budget Mistral allocations on old calibration inputs.

Strictly pinned to OLD calibration inputs (block-fit-inputs.i64, first 16x64 = 1,008 targets).
Never accepts any unseen/held-out document panel. Evaluates all candidate masks plus the exact
G03 fixed baseline and full GGUF Q4_K_M ceiling in a single layer-streamed pass.
"""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch as t
import torch.nn.functional as F

from harpq.integrity import sha256_file as digest
from harpq.sensitivity_allocation import (
    DEFAULT_CAP,
    DEFAULT_QUOTAS,
    allocate_exact_two_price,
    allocate_protected,
    canonical_prices,
    mask_summary,
)
from score_down_swap_probe import (
    ACT,
    CAP,
    CENSUS,
    FIT,
    G34_FULL_NLL,
    GG,
    LIB,
    OLD,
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


def build_candidates(g35_dir, fit_dir):
    r = json.loads((g35_dir / "receipt.json").read_text())
    def arr(name):
        p = g35_dir / (name + ".npy")
        assert digest(p) == r["arrays"][name]
        return np.load(p, allow_pickle=False)

    fit = json.loads(pinned(fit_dir / "fit.json", FIT))["arrays"]
    fp = fit_dir / "fixed.npy"
    assert digest(fp) == fit["fixed"]
    g03_fixed = np.load(fp, allow_pickle=False)
    prices = canonical_prices(32, 14)
    assert int(prices[g03_fixed].sum()) == CAP

    rel = arr("down_rel_sse_448")
    g2 = arr("grad_second_448")
    gnorm = arr("grad_norm_down_448")
    # Also test a simple depth-only / 2-bit-rescue control: uniform score within odd layers
    # (just to distinguish "moving bytes from even->odd" vs "ranking within layers"!)
    odd_only_raw = arr("raw_sse_448").copy()
    odd_only_raw[0::2] = 0.0

    masks = {
        "g03_fixed": g03_fixed.copy(),
        "prot_down_rel": allocate_protected(rel, DEFAULT_QUOTAS),
        "prot_fisher": allocate_protected(g2, DEFAULT_QUOTAS),
        "prot_gnorm_down": allocate_protected(gnorm, DEFAULT_QUOTAS),
        "opt_down_rel": allocate_exact_two_price(rel, prices, DEFAULT_CAP),
        "opt_fisher": allocate_exact_two_price(g2, prices, DEFAULT_CAP),
        "opt_gnorm_down": allocate_exact_two_price(gnorm, prices, DEFAULT_CAP),
        "opt_odd_raw_ctrl": allocate_exact_two_price(odd_only_raw, prices, DEFAULT_CAP),
        "full_q4km": None,  # External ceiling: native GGUF Q4_K_M on all 32 layers
    }
    return masks, r


def run(a):
    t0 = time.perf_counter()
    device = t.device(a.device)
    if device.type == "cpu":
        t.set_num_threads(a.threads)
    else:
        t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = False
    t.use_deterministic_algorithms(True)

    history = a.root / "mistral-refinement-regret-v1"
    rec = json.loads(pinned(history / "pair-stripe.QIsoyn/act/result.json", ACT))
    assert rec["inputs"] == OLD
    ids = np.frombuffer(pinned(history / "block-fit-inputs.i64", OLD), "<i8").reshape(32, 64)[:16].copy()
    g34_full_nll = np.load(a.g34 / "full_nll.npy", allow_pickle=False)
    assert digest(a.g34 / "full_nll.npy") == G34_FULL_NLL

    masks, g35_receipt = build_candidates(a.g35, a.fit)
    arm_names = list(masks.keys())
    rows = json.loads(pinned(a.census, CENSUS))["records"]
    cent, flags = load_calibration(a.learned)
    bank = GgufBank(a.gguf, a.lib, device)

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

    with t.no_grad(), closing(PackSource(a.base, a.learned, rows, device)) as source:
        emb = net.model.embed_tokens(input_ids)
        hiddens = {name: emb.clone() for name in arm_names}

        for i, layer in enumerate(layers):
            family = order[7 * i:7 * i + 7]
            common_w = {n: bank.tensor(n) for n in family if not n.endswith(("mlp.gate_proj", "mlp.up_proj"))}
            gate, up, down = family[-3:]

            # Load HARP-Q low/high endpoints for all 14 groups of layer i once
            mu = t.from_numpy(cent[i].copy()).to(device)
            fl = t.from_numpy(flags[i]).to(device)
            lo_w = t.empty((2, 14336, 4096), device=device, dtype=t.float32)
            hi_w = t.empty((2, 14336, 4096), device=device, dtype=t.float32)
            for j in range(14):
                k = 14 * i + j
                p = source.get(k, 0)
                if i % 2:
                    w_lo = expand_group(p, mu, fl)
                    w_hi = expand_group(p, mu, fl, source.get(k, 1))
                else:
                    m = source.get(k, 1)
                    w_lo = expand_group(p, mu, fl, m)
                    w_hi = expand_group(p, mu, fl, m, source.get(k, 2))
                sl = slice(j * 1024, (j + 1) * 1024)
                lo_w[:, sl].copy_(w_lo.reshape(8, 2, 128, 4096).transpose(0, 1).reshape(2, 1024, 4096))
                hi_w[:, sl].copy_(w_hi.reshape(8, 2, 128, 4096).transpose(0, 1).reshape(2, 1024, 4096))

            # Native GGUF Q4_K_M gate/up for external ceiling arm
            gguf_gate = bank.tensor(gate)
            gguf_up = bank.tensor(up)
            # Even-layer hi_w is bit-exact with GGUF Q4_K_M: verify every even layer!
            if i % 2 == 0:
                assert t.equal(hi_w[0], gguf_gate) and t.equal(hi_w[1], gguf_up), f"even layer {i} Q4_K mismatch"

            net.model.layers = t.nn.ModuleList([layer])
            layer.self_attn.layer_idx = 0
            for name in arm_names:
                eng.active = dict(common_w)
                if name == "full_q4km":
                    eng.active[gate], eng.active[up] = gguf_gate, gguf_up
                else:
                    row_mask = masks[name][i]
                    g_w = lo_w[0].clone()
                    u_w = lo_w[1].clone()
                    for j in np.flatnonzero(row_mask):
                        sl = slice(int(j) * 1024, (int(j) + 1) * 1024)
                        g_w[sl].copy_(hi_w[0, sl])
                        u_w[sl].copy_(hi_w[1, sl])
                    eng.active[gate], eng.active[up] = g_w, u_w
                state.names.clear()
                hiddens[name] = net.model(inputs_embeds=hiddens[name], use_cache=False).last_hidden_state
                assert state.names == family
            del common_w, lo_w, hi_w, gguf_gate, gguf_up, eng.active
            print(f"layer {i:02d} done ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Evaluate exact fp64 NLL for every arm
        a.out.mkdir(parents=True, exist_ok=True)
        losses = {}
        saved = {}
        summary_arms = {}
        prices = canonical_prices(32, 14)
        for name in arm_names:
            rows_nll = []
            max_ce = 0.0
            for idx in range(16):
                logits = net.lm_head(norm(hiddens[name][idx])).double()
                truth = labels[idx]
                loss = logits.logsumexp(-1) - logits.gather(1, truth[:, None])[:, 0]
                ce = F.cross_entropy(logits, truth, reduction="none")
                max_ce = max(max_ce, float((loss - ce).abs().max()))
                rows_nll.append(loss.cpu().numpy())
            assert max_ce < 1e-10
            arr = np.stack(rows_nll)
            losses[name] = arr
            p = a.out / f"loss_{name}.npy"
            write_array(p, arr)
            saved[f"loss_{name}"] = digest(p)
            if masks[name] is not None:
                mp = a.out / f"mask_{name}.npy"
                write_array(mp, masks[name])
                saved[f"mask_{name}"] = digest(mp)
                minfo = mask_summary(masks[name], prices, DEFAULT_CAP)
            else:
                minfo = {"external_ceiling": "full_gguf_q4_k_m"}
            summary_arms[name] = {
                "mean_nll": float(arr.mean()),
                "ppl": float(np.exp(arr.mean())),
                "max_ce_diff": max_ce,
                **minfo,
            }

    # Verify g03_fixed parity vs G34 GPU-0 sealed full_nll
    parity_max = float(np.abs(losses["g03_fixed"] - g34_full_nll).max())
    assert parity_max < 1e-3, parity_max

    base_doc = losses["g03_fixed"].mean(axis=1)
    q4_doc = losses["full_q4km"].mean(axis=1)
    print("\n=== G36 Calibration Screen (OLD calibration 16x63 = 1,008 targets) ===")
    print(f"{'arm':18s} {'E+O':>8s} {'bytes':>11s} {'NLL':>9s} {'PPL':>9s} {'dNLL_base':>10s} {'relPPL%':>9s} {'wins/16':>7s} {'vs_Q4%':>8s}")
    for name in arm_names:
        info = summary_arms[name]
        doc = losses[name].mean(axis=1)
        dnll = float((doc - base_doc).mean())
        rppl = float(np.expm1(dnll) * 100.0)
        wins = int(np.sum(doc < base_doc))
        vs_q4 = float(np.expm1((doc - q4_doc).mean()) * 100.0)
        info.update(delta_nll_vs_g03=dnll, relative_ppl_pct_vs_g03=rppl, better_docs_vs_g03=wins, relative_ppl_pct_vs_q4=vs_q4)
        eo = "FULL_Q4" if name == "full_q4km" else f"{info['even_count']}E+{info['odd_count']}O"
        byt = "-" if name == "full_q4km" else f"{info['marginal_bytes']:,}"
        print(f"{name:18s} {eo:>8s} {byt:>11s} {info['mean_nll']:9.5f} {info['ppl']:9.4f} {dnll:+10.5f} {rppl:+8.2f}% {wins:4d}/16 {vs_q4:+7.2f}%")

    write_json(a.out / "receipt.json", dict(
        arrays=saved,
        arms=summary_arms,
        device=str(device),
        threads=a.threads if device.type == "cpu" else None,
        torch=str(t.__version__),
        gguf=GG,
        native_lib=LIB,
        census=CENSUS,
        fit=FIT,
        input_file=OLD,
        g34_full_nll=G34_FULL_NLL,
        g35_receipt=digest(a.g35 / "receipt.json"),
        g03_parity_max_abs=parity_max,
        elapsed_s=round(time.perf_counter() - t0, 2),
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--g35", type=Path, required=True)
    ap.add_argument("--g34", type=Path, required=True)
    ap.add_argument("--census", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--learned", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
