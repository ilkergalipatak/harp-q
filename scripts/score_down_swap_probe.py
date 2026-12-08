"""G35 + G36 calibration-only probe: down_proj output features on G34 swaps and 448-group audit.

Reads ONLY the sealed old calibration inputs (block-fit-inputs.i64, first 16x64 = 1,008 targets)
and G34's sealed GPU-0 outputs. Never opens G33 or any new/unseen document panel.
"""
import argparse
from collections import Counter
from contextlib import closing
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path

import gguf
from gguf.quants import Q4_K, Q6_K
import numpy as np
import torch as t
import torch.nn.functional as F

from harpq.down_swap_probe import down_swap_features
from harpq.integrity import sha256_file as digest
from harpq.mistral_gguf_control import hf_row_order, layout
from harpq.odd_swap_probe import roster
from recoverable_gpu_decode import digits
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton

CENSUS = "19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0"
ACT = "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5"
CAT = "c31c324ed20ecf10a811660877137b8f0f0cc25afbdfa52c65369b394f22da78"
GG = "5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"
LIB = "456295990f954ebece84ea651d47bec46eb2e13d01f397d921ec3c9897edd490"
OLD = "3cc4bb6201e2f12c87e490ed4b51bf6e4bca0eb340c9b0423c6207e485894778"
FIT = "5195433eed17e5793eab29e750f1e06436d9070d3eb60b7e7139998936a0c16f"
G34_FULL_NLL = "9eacfbf297b2881fc3c308cbfb862cc6c9b770a642998ea92988f98e39a0b792"
G34_SSE = "95b932a25d6eb1946ba32ff6900a81d60e545e3630b3ba76d513e4c778b46fdb"
G34_ALL_NLL = "976350cd9ee407c4f4b540144393801981dfd05f1815b29ffdd670e3b957d2cf"
G34_CASES = "5d22f93e88c83c77d95ff24dde837b30485a3f356cfa4d8a4855895e0b5df2ac"
SIZE = (2621440, 1114112, 983040)
CAP = 229462016


def pinned(path, pin):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"wrong identity for {path}")
    return raw


def write_json(path, value):
    with open(path, "x") as f:
        print(json.dumps(value, sort_keys=True, allow_nan=False), file=f)


def write_array(path, value):
    with open(path, "xb") as f:
        np.save(f, value, allow_pickle=False)


def load_calibration(p):
    import struct
    raw = pinned(Path(p) / "catalog.bin", CAT)
    magic, n, c, l = struct.unpack_from("<8sIII", raw)
    assert magic == b"HQLAN001" and (c, l) == (1024, 5120)
    centers = np.frombuffer(raw, "<f4", 256, 20 + n).reshape(32, 2, 4)
    bits = np.unpackbits(np.frombuffer(raw, "u1", l, 20 + n + c), bitorder="little")
    lanes = (bits.reshape(-1, 5) @ (1 << np.arange(5, dtype="u1"))).reshape(32, 128, 2)
    flag = np.zeros((32, 128, 32), bool)
    np.put_along_axis(flag, lanes.astype("intp"), True, axis=2)
    assert (flag.sum(2) == 2).all() and np.isfinite(centers).all()
    return centers, flag.reshape(32, 4096)


class GgufBank:
    """Exact GGUF Q4_K / Q6_K / F32 reader verified against native libggml-base."""

    def __init__(self, path, lib, device):
        if digest(path) != GG or digest(lib) != LIB:
            raise ValueError("wrong GGUF or ggml library")
        self.device = t.device(device)
        self.spec = layout()
        self.reader = gguf.GGUFReader(str(path))
        self.ts = {x.name: x for x in self.reader.tensors}
        if (len(self.reader.tensors) != 291 or set(self.ts) != {v[0] for v in self.spec.values()}
                or Counter(x.tensor_type.name for x in self.ts.values()) != {"Q4_K": 193, "Q6_K": 33, "F32": 65}):
            raise ValueError("wrong GGUF graph")
        self.lib = ct.CDLL(str(lib))
        for k in ("q4", "q6"):
            fn = getattr(self.lib, "dequantize_row_" + k + "_K")
            fn.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int64)
            fn.restype = None
        self.audit = {}

    def tensor(self, name, allow_repeat=False):
        wire, shape, heads = self.spec[name]
        ten = self.ts[wire]
        kind = ten.tensor_type.name
        if (not allow_repeat and name in self.audit) or tuple(ten.shape[::-1]) != shape:
            raise ValueError("bad or duplicate tensor: " + name)
        h = sha256()
        data = ten.data
        if len(shape) == 1:
            if kind != "F32" or data.dtype != np.float32 or not np.isfinite(data).all():
                raise ValueError("bad norm")
            h.update(data)
            val = t.from_numpy(data.copy()).to(self.device)
        else:
            rows, cols = shape
            dec, size = {"Q4_K": (Q4_K, 144), "Q6_K": (Q6_K, 210)}[kind]
            if data.dtype != np.uint8 or data.shape != (rows, cols // 256 * size):
                raise ValueError("bad block stride")
            fn = {"Q4_K": self.lib.dequantize_row_q4_K, "Q6_K": self.lib.dequantize_row_q6_K}[kind]
            out_full = np.empty(shape, dtype="f4")
            for start in range(0, rows, 128):
                part = np.ascontiguousarray(data[start:start + 128])
                out = out_full[start:start + len(part)]
                fn(part.ctypes.data, out.ctypes.data, out.size)
                if name not in self.audit:
                    other = dec.dequantize_blocks(part.reshape(-1, size)).reshape(out.shape)
                    if not np.isfinite(out).all() or not np.array_equal(out, other):
                        raise ValueError("native/vendor mismatch " + wire)
                h.update(out)
            if heads:
                out_full = out_full[hf_row_order(rows, heads)]
            val = t.from_numpy(out_full).to(self.device)
        if name not in self.audit:
            self.audit[name] = [wire, kind, int(val.numel()), h.hexdigest()]
        elif h.hexdigest() != self.audit[name][3]:
            raise ValueError("changed repeated tensor " + name)
        return val


class PackSource:
    def __init__(self, base_dir, learned_dir, rows, device):
        import mmap
        self.rows = rows
        self.device = t.device(device)
        paths = [Path(base_dir) / "base.pack", Path(learned_dir) / "mid.pack", Path(learned_dir) / "tail.pack"]
        self.fd = [os.open(f, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW) for f in paths]
        self.buf = mmap.mmap(-1, max(SIZE))
        self.log = []

    def get(self, k, stage):
        n = SIZE[stage]
        with memoryview(self.buf)[:n] as v:
            assert os.preadv(self.fd[stage], [v], k * n) == n
            assert sha256(v).hexdigest() == self.rows[k]["raw"][stage]
            self.log.append((k, stage, n))
            return t.from_numpy(np.frombuffer(v, dtype=np.uint8).copy()).to(self.device)

    def close(self):
        for fd in self.fd:
            os.close(fd)
        self.buf.close()


def expand_group(p, mu, flags, mid=None, tail=None):
    source = p.reshape(16, 163840)
    hi = digits(source[:, 32768:])
    if mid is None:
        assert tail is None
        q = 4 * hi + mu.repeat(8, 1).gather(1, hi.long())
    else:
        mid = mid.reshape(16, 69632)
        shifts = t.arange(8, device=p.device, dtype=t.uint8)
        unpack = lambda v: ((v[..., None] >> shifts) & 1).reshape(16, 128, -1)
        q = (4 * hi.reshape(16, 128, 4096) + 2 * unpack(mid[:, :65536])).float()
        q[:, :, flags] += unpack(mid[:, 65536:])
        q[:, :, ~flags] += (0.5 if tail is None else unpack(tail.reshape(16, 61440)))
    q = q.reshape(-1, 8, 32)
    meta = source[:, :32768].reshape(-1, 16)
    a, b, c = meta[:, 4:8], meta[:, 8:12], meta[:, 12:16]
    s = t.cat((a & 63, (c & 15) | ((a >> 2) & 48)), 1)
    m = t.cat((b & 63, (c >> 4) | ((b >> 2) & 48)), 1)
    step = meta[:, :2].contiguous().view(t.float16).float() * s
    off = meta[:, 2:4].contiguous().view(t.float16).float() * m
    return (step[:, :, None] * q - off[:, :, None]).reshape(16, 128, 4096)


def load_layer_mlp_endpoints(i, fixed_row, source, cent, flags, device):
    mu = t.from_numpy(cent[i].copy()).to(device)
    fl = t.from_numpy(flags[i]).to(device)
    low_w = t.empty((2, 14336, 4096), device=device, dtype=t.float32)
    high_w = t.empty((2, 14336, 4096), device=device, dtype=t.float32)
    chosen_w = t.empty((2, 14336, 4096), device=device, dtype=t.float32)
    for j, paid in enumerate(fixed_row):
        k = 14 * i + j
        p = source.get(k, 0)
        if i % 2:
            w_lo = expand_group(p, mu, fl)
            w_hi = expand_group(p, mu, fl, source.get(k, 1))
        else:
            m = source.get(k, 1)
            w_lo = expand_group(p, mu, fl, m)
            w_hi = expand_group(p, mu, fl, m, source.get(k, 2))
        lo_gu = w_lo.reshape(8, 2, 128, 4096).transpose(0, 1).reshape(2, 1024, 4096)
        hi_gu = w_hi.reshape(8, 2, 128, 4096).transpose(0, 1).reshape(2, 1024, 4096)
        sl = slice(j * 1024, (j + 1) * 1024)
        low_w[:, sl].copy_(lo_gu)
        high_w[:, sl].copy_(hi_gu)
        chosen_w[:, sl].copy_(hi_gu if paid else lo_gu)
    return low_w, high_w, chosen_w


class LayerEngine:
    def __init__(self):
        self.active = {}
        self.gate_input = None
        self.product = None
        self.capture = False

    def linear(self, name, x, unused):
        y = F.linear(x, self.active[name])
        if self.capture:
            if name.endswith("mlp.gate_proj"):
                self.gate_input = x.detach()
            elif name.endswith("mlp.down_proj"):
                self.product = x.detach()
        return y


def run(a):
    device = t.device(a.device)
    if device.type == "cpu":
        t.set_num_threads(a.threads)
    else:
        t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = False
    t.use_deterministic_algorithms(True)

    # Pin all inputs identically to G34
    history = a.root / "mistral-refinement-regret-v1"
    rec = json.loads(pinned(history / "pair-stripe.QIsoyn/act/result.json", ACT))
    assert rec["inputs"] == OLD
    ids = np.frombuffer(pinned(history / "block-fit-inputs.i64", OLD), "<i8").reshape(32, 64)[:16].copy()
    assert ids.min() >= 0 and ids.max() < 32000

    fit = json.loads(pinned(a.fit / "fit.json", FIT))["arrays"]
    def load_fit(k):
        p = a.fit / (k + ".npy")
        assert digest(p) == fit[k]
        return np.load(p, allow_pickle=False)
    fixed, price = load_fit("fixed"), load_fit("price")
    cases = roster(fixed, price)
    assert len(cases) == 73 and (fixed * price).sum() == CAP

    # Load G34 GPU-0 sealed ground truth for parity verification
    g34_full_nll = np.load(a.g34 / "full_nll.npy", allow_pickle=False)
    assert digest(a.g34 / "full_nll.npy") == G34_FULL_NLL
    g34_sse = np.load(a.g34 / "sse.npy", allow_pickle=False)
    assert digest(a.g34 / "sse.npy") == G34_SSE
    g34_all_nll = np.load(a.g34 / "all_nll.npy", allow_pickle=False)
    assert digest(a.g34 / "all_nll.npy") == G34_ALL_NLL
    g34_cases = np.load(a.g34 / "cases.npy", allow_pickle=False)
    assert digest(a.g34 / "cases.npy") == G34_CASES
    assert g34_cases.tolist() == [list(c) for c in cases]

    rows = json.loads(pinned(a.census, CENSUS))["records"]
    assert [r["k"] for r in rows] == list(range(448))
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

    # Storage across 32 layers
    h_inputs = []         # list of 32 tensors on CPU (16, 63, 4096) fp32 -> 528 MiB total
    layer_h_norm2 = np.zeros((32, 16, 63), dtype="<f8")
    raw_sse_448 = np.zeros((32, 14), dtype="<f8")
    down_sse_448 = np.zeros((32, 14), dtype="<f8")
    down_rel_sse_448 = np.zeros((32, 14), dtype="<f8")
    # Per-layer swap data for layers 1 and 13 (exact G35 tensors on CPU fp32)
    swap_cache = {}
    rebuilt_raw_sse = []

    with closing(PackSource(a.base, a.learned, rows, device)) as source:
        # 1. Forward pass (no_grad) through all 32 layers
        with t.no_grad():
            h = net.model.embed_tokens(input_ids)
            for i, layer in enumerate(layers):
                h_inputs.append(h.detach().cpu())
                family = order[7 * i:7 * i + 7]
                eng.active = {n: bank.tensor(n) for n in family if not n.endswith(("mlp.gate_proj", "mlp.up_proj"))}
                low_w, high_w, chosen_w = load_layer_mlp_endpoints(i, fixed[i], source, cent, flags, device)
                gate, up, down = family[-3:]
                eng.active[gate], eng.active[up] = chosen_w[0], chosen_w[1]

                net.model.layers = t.nn.ModuleList([layer])
                layer.self_attn.layer_idx = 0
                skip = []
                hook = layer.post_attention_layernorm.register_forward_pre_hook(lambda mod, args: skip.append(args[0].detach()))
                eng.capture = True
                state.names.clear()
                h_next = net.model(inputs_embeds=h, use_cache=False).last_hidden_state
                hook.remove()
                eng.capture = False
                assert state.names == family and len(skip) == 1

                h_skip = skip[0]  # (16, 63, 4096)
                y_mlp = h_next - h_skip
                h_norm2 = h_next.double().square().sum(-1)  # (16, 63)
                layer_h_norm2[i] = h_norm2.cpu().numpy()
                w_down = eng.active[down]  # (4096, 14336)

                # Compute per-group low/high MLP product and down_proj deltas
                dy_groups = [] if i in (1, 13) else None
                raw_gaps = [] if i in (1, 13) else None
                for j in range(14):
                    sl = slice(j * 1024, (j + 1) * 1024)
                    z_lo = F.silu(F.linear(eng.gate_input, low_w[0, sl])) * F.linear(eng.gate_input, low_w[1, sl])
                    z_hi = F.silu(F.linear(eng.gate_input, high_w[0, sl])) * F.linear(eng.gate_input, high_w[1, sl])
                    dz_hl = z_hi - z_lo  # (16, 63, 1024)
                    raw_g = dz_hl.double().square().sum(-1)  # (16, 63)
                    dy_hl = F.linear(dz_hl, w_down[:, sl])  # (16, 63, 4096)
                    down_g = dy_hl.double().square().sum(-1)  # (16, 63)
                    raw_sse_448[i, j] = float(raw_g.mean())
                    down_sse_448[i, j] = float(down_g.mean())
                    down_rel_sse_448[i, j] = float((down_g / h_norm2.clamp_min(1e-30)).mean())
                    if i in (1, 13):
                        # Signed perturbation applied if group j flips from fixed to alt:
                        # paid donor -> flips high to low => -dz_hl => -dy_hl
                        # unpaid receiver -> flips low to high => +dz_hl => +dy_hl
                        sign = -1.0 if fixed[i, j] else 1.0
                        dy_groups.append((sign * dy_hl).cpu().numpy())
                        raw_gaps.append(raw_g.cpu().numpy())

                if i in (1, 13):
                    swap_cache[i] = dict(
                        dy_groups=dy_groups,
                        h_skip=h_skip.cpu().numpy(),
                        y_mlp=y_mlp.cpu().numpy(),
                    )
                    for _, d, r in [c for c in cases if c[0] == i]:
                        rebuilt_raw_sse.append((raw_gaps[d] - raw_gaps[r]).T)

                h = h_next
                del low_w, high_w, chosen_w, eng.active, eng.gate_input, eng.product, h_skip, y_mlp
                print(f"forward layer {i:02d} done", flush=True)

        # Verify exact FP32 cross-device parity against G34 GPU-0 baseline
        h_final = h.detach().requires_grad_(True)
        nll_rows = []
        max_ce_diff = 0.0
        total_loss = t.zeros((), device=device, dtype=t.float64)
        for idx in range(16):
            logits = net.lm_head(norm(h_final[idx])).double()
            truth = labels[idx]
            loss = logits.logsumexp(-1) - logits.gather(1, truth[:, None])[:, 0]
            ce = F.cross_entropy(logits, truth, reduction="none")
            max_ce_diff = max(max_ce_diff, float((loss - ce).abs().max()))
            nll_rows.append(loss.detach().cpu().numpy())
            total_loss = total_loss + loss.sum()
        full_nll = np.stack(nll_rows)
        assert max_ce_diff < 1e-10

        nll_parity_max = float(np.abs(full_nll - g34_full_nll).max())
        nll_parity_mean = float(np.abs(full_nll - g34_full_nll).mean())
        rebuilt_sse_arr = np.stack(rebuilt_raw_sse)
        sse_abs_diff = float(np.abs(rebuilt_sse_arr - g34_sse).max())
        sse_rel_diff = float((np.abs(rebuilt_sse_arr - g34_sse) / np.maximum(1.0, np.abs(g34_sse))).max())
        print(f"PARITY vs G34 GPU-0: full_nll max={nll_parity_max:.3e} mean={nll_parity_mean:.3e} | "
              f"raw_sse max_abs={sse_abs_diff:.3e} max_rel={sse_rel_diff:.3e}", flush=True)
        assert nll_parity_max < 1e-3 and sse_rel_diff < 1e-3, (nll_parity_max, sse_rel_diff)

        # 2. Exact backward pass (layer-by-layer gradient checkpointing)
        total_loss.backward()
        grad_h = h_final.grad.detach()  # (16, 63, 4096) fp32

        grad_first_448 = np.zeros((32, 14), dtype="<f8")   # mean <g_i, W_down_j (z_hi - z_lo)>
        grad_second_448 = np.zeros((32, 14), dtype="<f8")  # mean (<g_i, W_down_j (z_hi - z_lo)>)^2
        grad_abs_448 = np.zeros((32, 14), dtype="<f8")     # mean |<g_i, W_down_j (z_hi - z_lo)>|
        grad_norm_down_448 = np.zeros((32, 14), dtype="<f8")  # mean ||g_i||^2 * ||dy_hl||^2
        layer_grad_norm2 = np.zeros((32,), dtype="<f8")
        grads_for_g35 = {}
        max_adjoint_err = 0.0

        for i in range(31, -1, -1):
            layer = layers[i]
            family = order[7 * i:7 * i + 7]
            eng.active = {
                n: bank.tensor(n, allow_repeat=True)
                for n in family if not n.endswith(("mlp.gate_proj", "mlp.up_proj"))
            }
            low_w, high_w, chosen_w = load_layer_mlp_endpoints(i, fixed[i], source, cent, flags, device)
            gate, up, down = family[-3:]
            eng.active[gate], eng.active[up] = chosen_w[0], chosen_w[1]

            g_out = grad_h.detach()  # d(sum NLL)/d(h_out[i])
            layer_grad_norm2[i] = float(g_out.double().square().sum(-1).mean())
            if i in (1, 13):
                grads_for_g35[i] = g_out.cpu().numpy()

            # Recompute layer i with grad enabled on h_in[i]
            h_in_req = h_inputs[i].to(device).detach().requires_grad_(True)
            net.model.layers = t.nn.ModuleList([layer])
            layer.self_attn.layer_idx = 0
            eng.capture = True
            state.names.clear()
            h_out_i = net.model(inputs_embeds=h_in_req, use_cache=False).last_hidden_state
            eng.capture = False
            assert state.names == family
            h_out_i.backward(g_out)
            grad_h = h_in_req.grad.detach()

            # Compute exact per-group first-order and second-order gradient sensitivity
            with t.no_grad():
                w_down = eng.active[down]  # (4096, 14336)
                g_z = F.linear(g_out, w_down.T)  # (16, 63, 14336) = W_down^T @ g_out
                g_norm2 = g_out.double().square().sum(-1)  # (16, 63)
                for j in range(14):
                    sl = slice(j * 1024, (j + 1) * 1024)
                    z_lo = F.silu(F.linear(eng.gate_input, low_w[0, sl])) * F.linear(eng.gate_input, low_w[1, sl])
                    z_hi = F.silu(F.linear(eng.gate_input, high_w[0, sl])) * F.linear(eng.gate_input, high_w[1, sl])
                    dz_hl = z_hi - z_lo
                    # Adjoint inner product <g_out, W_down[:, sl] @ dz_hl> == <g_z[:, :, sl], dz_hl>
                    dot_adj = (g_z[:, :, sl].double() * dz_hl.double()).sum(-1)  # (16, 63)
                    dy_hl = F.linear(dz_hl, w_down[:, sl])
                    if j == 0:
                        dot_dir = (g_out.double() * dy_hl.double()).sum(-1)
                        max_adjoint_err = max(max_adjoint_err, float((dot_adj - dot_dir).abs().max()))
                    down_g = dy_hl.double().square().sum(-1)
                    grad_first_448[i, j] = float(dot_adj.mean())
                    grad_second_448[i, j] = float(dot_adj.square().mean())
                    grad_abs_448[i, j] = float(dot_adj.abs().mean())
                    grad_norm_down_448[i, j] = float((g_norm2 * down_g).mean())

            del low_w, high_w, chosen_w, eng.active, eng.gate_input, eng.product, h_in_req, h_out_i, g_out
            print(f"backward layer {i:02d} done (max_adjoint_err={max_adjoint_err:.2e})", flush=True)

        assert max_adjoint_err < 1e-3, max_adjoint_err

    # 3. Assemble all G35 73-swap down_proj feature grids of shape (73, 63, 16)
    feat_names = (
        "down_sse", "down_cross", "down_joint_norm2", "down_rel_sse",
        "resid_delta_norm2", "mlp_proj", "skip_proj", "grad_dot",
    )
    grids = {k: np.empty((73, 63, 16), dtype="<f8") for k in feat_names}
    for idx, (layer_i, d, r) in enumerate(cases):
        sc = swap_cache[layer_i]
        feats = down_swap_features(
            sc["dy_groups"][d], sc["dy_groups"][r], sc["h_skip"], sc["y_mlp"], grad=grads_for_g35[layer_i]
        )
        for k in feat_names:
            grids[k][idx] = feats[k].T  # (16, 63) -> (63, 16) matching G34 convention

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    saved = {}
    for k, arr in [
        ("full_nll_rebuilt", full_nll),
        ("raw_sse_rebuilt", rebuilt_sse_arr),
        ("raw_sse_448", raw_sse_448),
        ("down_sse_448", down_sse_448),
        ("down_rel_sse_448", down_rel_sse_448),
        ("grad_first_448", grad_first_448),
        ("grad_second_448", grad_second_448),
        ("grad_abs_448", grad_abs_448),
        ("grad_norm_down_448", grad_norm_down_448),
        ("layer_h_norm2", layer_h_norm2),
        ("layer_grad_norm2", layer_grad_norm2),
        *((k, grids[k]) for k in feat_names),
    ]:
        p = out / (k + ".npy")
        write_array(p, arr)
        saved[k] = digest(p)

    write_json(out / "receipt.json", dict(
        arrays=saved,
        device=str(device),
        threads=a.threads if device.type == "cpu" else None,
        torch=str(t.__version__),
        gguf=GG,
        native_lib=LIB,
        census=CENSUS,
        catalog=CAT,
        fit=FIT,
        input_file=OLD,
        first16=sha256(ids.tobytes()).hexdigest(),
        g34_full_nll=G34_FULL_NLL,
        g34_sse=G34_SSE,
        g34_all_nll=G34_ALL_NLL,
        g34_cases=G34_CASES,
        parity=dict(
            full_nll_max_abs=nll_parity_max,
            full_nll_mean_abs=nll_parity_mean,
            raw_sse_max_abs=sse_abs_diff,
            raw_sse_max_rel=sse_rel_diff,
            ce_diff_max=max_ce_diff,
            adjoint_err_max=max_adjoint_err,
        ),
        targets=1008,
        comparisons=73584,
        layers=32,
        common=len(bank.audit),
    ))
    print("G35/G36 DONE ->", out / "receipt.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--census", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--learned", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--g34", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
