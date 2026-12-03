"""Mistral gate/up, four independent width-one requests; no scores or new articles."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from budget_scope import cgroup, read_bytes
from protected_jit import serve_layer, verify_reads
from protected_rate import LayerBuyer, protected_buy
from screen_middle_purchase import GPU, GG, check_idle, digest, gpu_lock, pinned, product, verify_cuda_mask, write_json
from serve_middle_bank import BANK, Bank, ZERO, checked, decode_mid, decode_parent, device, expand

FIT = "5195433eed17e5793eab29e750f1e06436d9070d3eb60b7e7139998936a0c16f"
CAPTURE = "628713dfa709c4f791f127a939f0835345c4d804402409aba57cca21d98235fb"
POS = (0, 511, 512, 1023)
QUOTAS = (84, 133)


def pin_tensor(x):
    return sha256(x.detach().contiguous().cpu().numpy()).hexdigest()


def guard(allowed):
    allowed = {p.resolve() for p in allowed}
    opened = set()
    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0]))
            if p.suffix in (".pack", ".gguf", ".safetensors"):
                if p.resolve() not in allowed:
                    raise PermissionError("weight source outside this process: " + p.name)
                opened.add(p.resolve())
    sys.addaudithook(hook)
    return allowed, opened


def inputs(out):
    fit = Path(os.environ["FITDIR"])
    cap = Path(os.environ["CAPDIR"])
    prior = json.loads(pinned(fit/"fit.json", FIT))
    hist = json.loads(pinned(cap/"capture.json", CAPTURE))
    assert hist["rehearsal"] and not hist["scored"] and hist["matched_old_layers"] == 32
    fit_arrays = []
    for name in ("gain", "energy"):
        p = fit/(name+".npy")
        if digest(p) != prior["arrays"][name]:
            raise ValueError("wrong fit coefficients")
        fit_arrays.append(np.load(p, allow_pickle=False))
    acts = []
    for i, pin in enumerate(hist["acts"]):
        path = cap/f"{i:02}.bf16"
        if digest(path) != pin or path.stat().st_size != 1024*4096*2:
            raise ValueError("wrong fit capture")
        a = np.memmap(path, mode="r", dtype="<u2", shape=(1024,4096))
        acts.append(torch.from_numpy(a[list(POS)].copy()).cuda().view(torch.bfloat16).float())
    return fit_arrays, acts


class PaidReader:
    """A split-bank reader; compressed low parents live until this layer commits."""
    def __init__(self, bank):
        self.bank = bank
        self.h2d = [0, 0, 0]

    def upload(self, stage, raw):
        self.h2d[stage] += len(raw)
        return device(raw)

    def low(self, k, x):
        b = self.bank
        i = k//14
        raw, n, pin, dep = b.body(k, 0, ZERO)
        host = checked(decode_parent(raw, b.codec), n, pin)
        p = self.upload(0, host)
        mid = None
        if i%2 == 0:
            raw, n, pin, dep = b.body(k, 1, dep)
            mid = self.upload(1, checked(decode_mid(raw, host, b.codec), n, pin))
            host = None
        w = expand(p, b.mu[i], b.flags[i], mid)
        return (p, mid, dep, host), product(x, w)

    def refined(self, k, ticket, x):
        b = self.bank
        i = k//14
        p, mid, dep, host = ticket
        tail = None
        if i%2:
            raw, n, pin, _ = b.body(k, 1, dep)
            mid = self.upload(1, checked(decode_mid(raw, host, b.codec), n, pin))
        else:
            raw, n, pin, _ = b.body(k, 2, dep)
            if raw[:1] != bytes(1):
                raise ValueError("wrong tail encoding")
            tail = self.upload(2, checked(raw[1:], n, pin))
        return product(x, expand(p, b.mu[i], b.flags[i], mid, tail))


def serve(out, fit, acts):
    allowed, opened = guard(Path("split")/f"{s}.pack" for s in range(3))
    b = Bank("split")
    records, traces = [], []
    try:
        for t, pos in enumerate(POS):
            buyer = LayerBuyer(*fit, QUOTAS, 1)
            reader = PaidReader(b)
            masks, products = [], []
            b.trace.clear()
            before, guest0 = b.paid, read_bytes()
            b.start(t)
            for i, layer in enumerate(acts):
                x = layer[t:t+1]
                m, y = serve_layer(i, 14, lambda k: reader.low(k, x),
                    lambda v: v.double().square().sum().item(), buyer.commit,
                    lambda k, ticket: reader.refined(k, ticket, x))
                masks.append(m)
                products.append([pin_tensor(z) for z in y])
            buyer.finish()
            torch.cuda.synchronize()
            guest = read_bytes() - guest0
            mask = np.stack(masks)
            trace = [r[1:] for r in b.trace]
            bill = verify_reads(mask, trace, b.index, b.idxsize, QUOTAS)
            if (bill["total"] != b.paid-before or bill["marginal"] != 229462016
                    or guest < bill["total"] or b.cache or bill["stage_reads"] != [448,357,84]):
                raise ValueError("unaccounted file traffic")
            expected = [n*z for n,z in zip(bill["stage_reads"], (2621440,1114112,983040), strict=True)]
            if reader.h2d != expected:
                raise ValueError("unaccounted weight upload")
            traces.append(trace)
            records.append(dict(pos=pos, mask=mask.tolist(), products=products, bill=bill,
                                weight_h2d=reader.h2d, guest=guest))
            print("verified paid request", pos, bill, flush=True)
    finally:
        b.close()
    if opened != allowed:
        raise ValueError("unexpected weight sources")
    write_json(out/"reads.json", traces)
    return dict(records=records, trace=digest(out/"reads.json"), bank=BANK,
                opened=sorted(p.name for p in opened))


def native_weights(ts, i, j, cent, flags):
    """Decode GGUF's native scales, minima and nibbles; no split weights or frames."""
    from gguf.quants import Q4_K
    low, high = [], []
    for role, name in enumerate(("gate","up")):
        raw = ts[f"blk.{i}.ffn_{name}.weight"].data[j*1024:(j+1)*1024].reshape(-1,144)
        packed = raw[:,16:].reshape(-1,4,1,32)
        q = ((packed >> np.array([0,4],"u1").reshape(1,1,2,1)) & 15).reshape(1024,4096)
        parent = (q&12).astype("f4") + cent[role][q>>2]
        middle = np.where(flags, q, (q&14).astype("f4")+.5)
        s, m = Q4_K.get_scale_min(raw[:,4:16])
        step = raw[:,:2].copy().view("<f2").astype("f4")*s
        off = raw[:,2:4].copy().view("<f2").astype("f4")*m
        for v, code in ((low,parent if i%2 else middle), (high,middle if i%2 else q)):
            v.append((step[:,:,None]*code.reshape(-1,8,32)-off[:,:,None]).reshape(8,128,4096))
    def gpu(parts):
        return torch.from_numpy(np.stack(parts, axis=1).reshape(16,128,4096)).cuda()
    return gpu(low), gpu(high)


def oracle(out, fit, acts, served_pin):
    import gguf
    from screen_middle_purchase import calibration
    g = Path(os.environ["G"])
    allowed, opened = guard([g])
    if digest(g) != GG:
        raise ValueError("incorrect native GGUF")
    ts = {v.name:v for v in gguf.GGUFReader(str(g)).tensors}
    cent, flags = calibration(Path(os.environ["P"]))
    power = np.empty((4,32,14), dtype="f8")
    pins = np.empty((4,32,14,2), dtype="S64")
    for i in range(32):
        for j in range(14):
            lo, hi = native_weights(ts,i,j,cent[i],flags[i])
            for t in range(4):
                x = acts[i][t:t+1]
                a, b = product(x, lo), product(x, hi)
                power[t,i,j] = a.double().square().sum().item()
                pins[t,i,j] = (pin_tensor(a), pin_tensor(b))
        print("native reference layer", i, flush=True)
    # Open the outcome only after calculating all independent native endpoints.
    report = json.loads(pinned(out/"serve.json", served_pin))
    trace = json.loads(pinned(out/"reads.json", report["trace"]))
    from price_online_lease import catalog
    idx_n, ix = catalog("split")
    for t, r in enumerate(report["records"]):
        now = fit[0]*np.divide(power[t],fit[1],out=np.ones_like(fit[0]),where=fit[1]!=0)
        m = protected_buy(fit[0], now, QUOTAS)
        want = np.where(m, pins[t,:,:,1], pins[t,:,:,0]).astype("U64")
        if (r["pos"] != POS[t] or not np.array_equal(r["mask"],m)
                or not np.array_equal(r["products"], want)
                or verify_reads(m,trace[t],ix,idx_n,QUOTAS) != r["bill"]):
            raise ValueError("independent mask, endpoint or file trace mismatch")
    if len(report["records"]) != 4 or len(trace) != 4 or opened != allowed:
        raise ValueError("incomplete native validation")
    return dict(serve=served_pin, native=GG, masks=4, checked_products=4*448,
                checked_values=4*448*1024, opened=sorted(p.name for p in opened))


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise RuntimeError("requires pinned GPU and active checks")
    out, phase = Path(os.environ["OUT"]), sys.argv[1]
    if phase not in ("serve", "oracle"):
        raise ValueError("unknown phase")
    with gpu_lock(GPU), torch.inference_mode():
        cg = cgroup(4)
        idle = check_idle(GPU)
        verify_cuda_mask(GPU)
        torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        fit, acts = inputs(out)
        rec = serve(out,fit,acts) if phase == "serve" else oracle(out,fit,acts,sys.argv[2])
        rec.update(gpu=GPU, idle=idle, cuda=torch.version.cuda, torch=str(torch.__version__),
                   positions=POS, fit=FIT, capture=CAPTURE, host_peak=int((cg/"memory.peak").read_text()),
                   gpu_reserved=torch.cuda.max_memory_reserved(), scope=cg.name, quality_scored=False)
        write_json(out/(phase+".json"), rec)
