"""G37 blind full-Mistral evaluation: score frozen calibration-only allocations on 32 blind documents."""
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
    allocate_exact_two_price,
    canonical_prices,
    mask_summary,
)
from score_down_swap_probe import (
    CAP,
    CENSUS,
    FIT,
    GG,
    LIB,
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
G35_GRAD_NORM_DOWN = "2e41d04867028889cbee1e8f76a9efe253cbaa21ad4070fbc5d831eb7792b0a2"
G30_PIN = "c18190a05f9817fb5f8f0214183fca9a314f212ed141fcb648befc785addcc4b"
G32_PIN = "08f28c52e136c35b1d2d37de0644694de2e606792e36485dedc85a34d742c0c6"
G33_PIN = "d933625d28488d414bf5aa21ab198c6e233953d4eb8fecf20ffd2cae59a4842c"


def load_frozen_masks(g35_dir, fit_dir):
    fit = json.loads(pinned(fit_dir / "fit.json", FIT))["arrays"]
    fp = fit_dir / "fixed.npy"
    assert digest(fp) == fit["fixed"]
    g03_fixed = np.load(fp, allow_pickle=False)

    g2_path = g35_dir / "grad_second_448.npy"
    gn_path = g35_dir / "grad_norm_down_448.npy"
    assert digest(g2_path) == G35_GRAD_SECOND
    assert digest(gn_path) == G35_GRAD_NORM_DOWN
    g2 = np.load(g2_path, allow_pickle=False)
    gn = np.load(gn_path, allow_pickle=False)

    prices = canonical_prices(32, 14)
    assert int(prices[g03_fixed].sum()) == CAP
    return {
        "g03_fixed": g03_fixed.copy(),
        "opt_fisher": allocate_exact_two_price(g2, prices, DEFAULT_CAP),
        "opt_gnorm_down": allocate_exact_two_price(gn, prices, DEFAULT_CAP),
        "full_q4km": None,
    }


def run(a):
    t0 = time.perf_counter()
    device = t.device(a.device)
    if device.type == "cpu":
        t.set_num_threads(a.threads)
    else:
        t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = False
    t.use_deterministic_algorithms(True)

    # Authenticate blind panel seal strictly
    seal = json.loads(pinned(a.panel / "seal.json", a.seal_sha))
    assert (
        seal["admitted"] is True
        and seal["collisions"] == 0
        and seal["previous_panels"] == [G30_PIN, G32_PIN, G33_PIN]
        and seal["available_after_previous"] == 46
        and seal["rule_sha256"] == a.rule_sha
        and len(seal["rows"]) == 32
    )
    ids_path = a.panel / "ids.npy"
    assert digest(ids_path) == seal["ids_sha256"]
    ids = np.load(ids_path, allow_pickle=False)
    assert ids.shape == (32, 64) and ids.dtype == np.int64 and ids.min() >= 0 and ids.max() < 32000

    masks = load_frozen_masks(a.g35, a.fit)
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

            gguf_gate = bank.tensor(gate)
            gguf_up = bank.tensor(up)
            if i % 2 == 0:
                assert t.equal(hi_w[0], gguf_gate) and t.equal(hi_w[1], gguf_up)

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
            print(f"blind layer {i:02d} done ({time.perf_counter()-t0:.1f}s)", flush=True)

        assert len(bank.audit) == 291
        a.out.mkdir(parents=True, exist_ok=True)
        saved = {}
        arms_meta = {}
        prices = canonical_prices(32, 14)
        for name in arm_names:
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
            arms_meta[name] = {
                "mean_nll": float(arr.mean()),
                "ppl": float(np.exp(arr.mean())),
                "max_ce_diff": max_ce,
                **minfo,
            }

    write_json(a.out / "receipt.json", dict(
        arrays=saved,
        arms=arms_meta,
        device=str(device),
        threads=a.threads if device.type == "cpu" else None,
        torch=str(t.__version__),
        gguf=GG,
        native_lib=LIB,
        census=CENSUS,
        fit=FIT,
        g35_grad_second=G35_GRAD_SECOND,
        g35_grad_norm_down=G35_GRAD_NORM_DOWN,
        panel_seal=a.seal_sha,
        rule_sha256=a.rule_sha,
        docs=32,
        targets=2016,
        layers=32,
        tensors_audited=len(bank.audit),
        elapsed_s=round(time.perf_counter() - t0, 2),
    ))
    print("G37 BLIND RUN COMPLETE ->", a.out / "receipt.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--seal-sha", required=True)
    ap.add_argument("--rule-sha", required=True)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--g35", type=Path, required=True)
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
