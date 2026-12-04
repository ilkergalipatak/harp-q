"""Separate paid predictor, privileged measurements and decision. No language score."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from protected_rate import LayerBuyer, evaluate, protected_buy
from screen_middle_purchase import (ACT, CAT, CENSUS, GG, GPU, SIZE, Source, calibration,
                                    cgroup, check_idle, digest, expand, gpu_lock, native_check,
                                    pinned, product, verify_cuda_mask, write_array, write_json)

FIT = "5195433eed17e5793eab29e750f1e06436d9070d3eb60b7e7139998936a0c16f"
OLD_POLICY = "e85adf630aa76a772e423bc02dbba47b8fbad004b3d2ea2d4cf0a29dc6aee260"
OLD_ERROR = "464f339e92d17ca2550e1a320ac5f807660a8e2405f3ee74be2e17d2340f7167"
QUOTAS = (84, 133)


def array(folder, name, pin, shape):
    path = folder / (name + ".npy")
    if digest(path) != pin:
        raise ValueError("changed sealed " + name)
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.shape != shape:
        raise ValueError("unexpected array shape: " + name)
    return a


def run(args):
    archive, out = args.archive.resolve(strict=True), args.out.resolve(strict=True)
    if archive == out or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("wrong work area or GPU")
    fit = json.loads(pinned(args.fit / "fit.json", FIT))
    gain, mean, fixed, price = [array(args.fit, k, fit["arrays"][k], (32, 14))
                                for k in ("gain", "energy", "fixed", "price")]
    rehearsal = args.capture_pin == ACT
    cap = json.loads(pinned(args.capture / ("result.json" if rehearsal else "capture.json"), args.capture_pin))
    if not rehearsal and (cap["panel_seal"] != args.seal or not cap["admitted"]
                          or cap["shape"] != [16, 64, 4096] or cap["gpu"] != args.gpu
                          or args.seal is None or len(cap["acts"]) != 32):
        raise ValueError("no independently sealed fresh capture")
    if rehearsal and args.seal is not None:
        raise ValueError("an old capture can never be admitted")
    bind = dict(capture=args.capture_pin, panel_seal=args.seal, fit=FIT, rehearsal=rehearsal,
                admitted=not rehearsal, scored=False)
    shape = (1024, 32, 14)
    if args.phase != "policy":
        policy = json.loads(pinned(out / "policy.json", args.policy_pin))
        if any(policy[k] != v for k, v in bind.items()):
            raise ValueError("mask belongs to a different run")
        mask = array(out, "mask", policy["mask"], shape)
        power = array(out, "power", policy["power"], shape)
        if (mask.dtype != bool or not ((mask * price).sum((1, 2)) == 229462016).all()
                or not all((mask[:, p::2].sum((1, 2)) == q).all() for p, q in enumerate(QUOTAS))):
            raise ValueError("invalid sealed purchase")
    if args.phase == "audit":
        rec = json.loads(pinned(out / "error.json", args.error_pin))
        if rec["policy"] != args.policy_pin or any(rec[k] != v for k, v in bind.items()):
            raise ValueError("endpoint measurements belong to a different run")
        err = array(out, "error", rec["errors"], shape)
        for t in range(len(power)):
            now = gain * np.divide(power[t], mean, out=np.ones_like(gain), where=mean != 0)
            np.testing.assert_array_equal(mask[t], protected_buy(gain, now, QUOTAS))
        audit = dict(bind, policy=args.policy_pin, error=args.error_pin, scalar_masks=len(power),
                     bytes_per_position=229462016)
        if rehearsal:
            for arr, fname, meta, pin in ((power, "scores", "policy", OLD_POLICY),
                                          (err, "errors", "error", OLD_ERROR)):
                old = json.loads(pinned(archive / (meta + ".json"), pin))
                ref = array(archive, fname, old[fname], (32, 2048, 14))[:, :1024]
                np.testing.assert_allclose(arr.transpose(1, 0, 2), ref, rtol=1e-5, atol=1e-12)
                np.testing.assert_array_equal(arr.transpose(1, 0, 2), ref)
                audit[fname + "_bit_identical"] = bool(np.array_equal(arr.transpose(1, 0, 2), ref))
        else:
            audit.update(scored=True, decision=evaluate(err, fixed, mask, QUOTAS))
        write_json(out / "audit.json", audit)
        return
    cg = cgroup(4)
    idle = check_idle(args.gpu)
    verify_cuda_mask(args.gpu)
    torch.cuda.set_per_process_memory_fraction((8 << 30) / torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    oracle = args.phase == "error"
    rows = json.loads(pinned(archive.parent / "census.json", CENSUS))["records"]
    if [r["k"] for r in rows] != list(range(448)):
        raise ValueError("unknown packet order")
    cent, flags = calibration(Path(os.environ["P"]))
    if oracle:
        import gguf
        g = Path(os.environ["G"])
        if digest(g) != GG:
            raise ValueError("different native reference")
        ts = {v.name: v for v in gguf.GGUFReader(str(g)).tensors}
    else:
        buyer = LayerBuyer(gain, mean, QUOTAS, 1024)
        picks = np.empty(shape, dtype=bool)
    values = np.empty(shape, dtype="<f8")
    store = Source(rows, oracle)
    try:
        for i in range(32):
            path = args.capture / f"{i:02}.bf16"
            n = 2048 if rehearsal else 1024
            if path.stat().st_size != n*4096*2 or digest(path) != cap["acts"][i]:
                raise ValueError("wrong activation")
            host = np.fromfile(path, "<u2", count=1024*4096).reshape(1024, 4096)
            # Match the historical GEMM geometry without reading another real token.
            x = torch.zeros((2048, 4096), device="cuda", dtype=torch.float32)
            x[:1024].copy_(torch.from_numpy(host).cuda().view(torch.bfloat16))
            fl, mu = torch.from_numpy(flags[i]).cuda(), torch.from_numpy(cent[i].copy()).cuda()
            for j in range(14):
                k = 14*i+j
                p = store.get(k, 0)
                mid = None if i % 2 else store.get(k, 1)
                low = expand(p, mu, fl, mid)
                prod = product(x, low)
                row = prod.double().square().sum(1)[:1024].cpu().numpy()
                if oracle:
                    np.testing.assert_array_equal(row, power[:, i, j])
                    high = (expand(p, mu, fl, store.get(k, 1)) if i % 2
                            else expand(p, mu, fl, mid, store.get(k, 2)))
                    if j == 0:
                        native_check(ts, i, low, high, cent[i], flags[i])
                    row = (product(x, high).double()-prod.double()).square().sum(1)[:1024].cpu().numpy()
                values[:, i, j] = row
            if not oracle:
                picks[:, i] = buyer.commit(i, values[:, i])
            print(args.phase, i, flush=True)
    finally:
        store.close()
    wanted = [(k, s, SIZE[s]) for k in range(448) for s in
              range((2 if k//14 % 2 else 3) if oracle else (1 if k//14 % 2 else 2))]
    if store.log != wanted or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("incomplete measurement or unexpected packet access")
    rec = dict(bind, gpu=args.gpu, idle=idle, cuda=torch.version.cuda, torch=str(torch.__version__),
               scope=cg.name, gemm_rows=2048, real_rows=1024, padding="zero",
               stage_reads=[sum(s == i for _, s, _ in wanted) for i in range(3)],
               bank_bytes=sum(n for _, _, n in wanted), catalog=CAT, census=CENSUS,
               native_endpoint_checks=128 if oracle else 0, host_peak=int((cg/"memory.peak").read_text()),
               gpu_reserved=torch.cuda.max_memory_reserved())
    if oracle:
        write_array(out/"error.npy", values)
        rec.update(errors=digest(out/"error.npy"), policy=args.policy_pin)
    else:
        buyer.finish()
        write_array(out/"mask.npy", picks)
        write_array(out/"power.npy", values)
        rec.update(mask=digest(out/"mask.npy"), power=digest(out/"power.npy"))
    write_json(out/(args.phase + ".json"), rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("policy", "error", "audit"))
    for arg in ("archive", "fit", "out", "capture"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--capture-pin", required=True)
    ap.add_argument("--gpu", default=GPU)
    for arg in ("seal", "policy-pin", "error-pin"):
        ap.add_argument("--" + arg)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("packet decoder checks are required")
    with gpu_lock(args.gpu), torch.inference_mode():
        run(args)
