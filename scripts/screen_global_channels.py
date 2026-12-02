"""Reproduce the WSL global-channel screening experiment in a fresh study cwd."""
import argparse
import json
import os
from pathlib import Path

import gguf
from gguf.quants import Q4_K
import numpy as np
import torch

from budget_scope import cgroup
from harpq import global_channels, protected_lanes
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask
from run_protected_lanes import evaluate

PINS = {
    "gguf": "5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32",
    "acts": "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5",
    "old": "c4bf88207ee3b57edce243d7eaf3365c432bdef2bfc7e8356c420e1710fdfcbe",
    "errors": "646e824bde7fdab0073164efcc0d2f7d4fb403085c8d7903933d3d5579b6293b",
    "selector": "bd9375a29f0fcfa65aa61b8a73216ea1c5e148b136b21f46669709e3d449e7cf",
}
WIRE = Path("selector.bin")


def inputs():
    g, a, old = (Path(os.environ[k]) for k in ("G", "A", "LS"))
    assert sha256_file(g) == PINS["gguf"] and sha256_file(a/"result.json") == PINS["acts"]
    assert sha256_file(old/"lanes.bin") == PINS["old"]
    prev = protected_lanes.decode((old/"lanes.bin").read_bytes(), (32, 128, 2))
    tensors = {v.name: v for v in gguf.GGUFReader(str(g)).tensors}
    pins = json.loads((a/"result.json").read_bytes())["acts"]
    assert len(pins) == 32
    for i, pin in enumerate(pins):
        f = a/f"{i:02}.bf16"
        assert f.stat().st_size == 16777216 and sha256_file(f) == pin
        roles = [tensors[f"blk.{i}.ffn_{role}.weight"] for role in ("gate", "up")]
        assert all(m.tensor_type.name == "Q4_K" and m.data.shape == (14336, 2304) for m in roles)
        yield i, f, roles, protected_lanes.mask(prev[i], 4096)


def fit():
    cgroup(4)
    raw = bytearray()
    for _, f, roles, _ in inputs():
        bits = np.fromfile(f, "<u2", count=1024*4096).astype("<u4") << 16
        energy = np.square(bits.view("<f4").reshape(-1, 4096), dtype="f8").sum(0)
        group_cost = np.zeros(128)
        for m in roles:
            for j in range(0, 14336, 1024):
                b = m.data[j:j+1024].reshape(-1, 144)
                scales, _ = Q4_K.get_scale_min(b[:, 4:16])
                step = b[:, :2].copy().view("<f2").astype("f4") * scales
                group_cost += np.square(step, dtype="f8").reshape(-1, 128).sum(0)
        raw.extend(global_channels.pack(global_channels.choose(energy, group_cost, 256), 4096))
    with WIRE.open("xb") as out:
        out.write(raw)
    assert len(raw) == 5536 and sha256_file(WIRE) == PINS["selector"]


def screen():
    scope = cgroup(4)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert sha256_file(WIRE) == PINS["selector"]
    old_errors = Path(os.environ["LS"])/"errors.npy"
    assert sha256_file(old_errors) == PINS["errors"]
    raw = WIRE.read_bytes()
    errors = np.zeros((3, 32, 2))
    checks, worst = 0, 0.
    with gpu_lock(gpu), torch.inference_mode():
        check_idle(gpu)
        verify_cuda_mask(gpu)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        for i, f, roles, prev in inputs():
            x = np.fromfile(f, "<u2", offset=8388608).reshape(1024, 4096)
            x = torch.from_numpy(x).cuda().view(torch.bfloat16).float()
            ids = global_channels.unpack(raw[i*173:(i+1)*173], 4096, 256)
            mask = np.zeros((2, 4096), dtype=bool)
            mask[0] = prev
            mask[1, list(ids)] = True
            flags = torch.from_numpy(mask).cuda()
            for r, matrix in enumerate(roles):
                errors[:, i, r], discrepancy, n = evaluate(matrix, x, flags)
                checks += n
                worst = max(worst, discrepancy)
    assert checks == 192 and np.isfinite(errors).all()
    np.testing.assert_array_equal(errors[:2], np.load(old_errors, allow_pickle=False)[[0, 2]])
    gain = 100*(1-errors[2].sum(0)/errors[1].sum(0))
    wins = (errors[2] < errors[1]).sum(0)
    with Path("proxy.npy").open("xb") as f:
        np.save(f, errors, allow_pickle=False)
    result = dict(gain=gain.tolist(), wins=wins.tolist(), checks=checks, worst=worst,
                  passed=bool((gain >= 5).all() and (wins >= 24).all()),
                  sha=sha256_file(Path("proxy.npy")), selector=PINS["selector"],
                  scope=scope.name, gpu=gpu)
    with Path("proxy.json").open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "screen"))
    {"fit": fit, "screen": screen}[p.parse_args().stage]()
