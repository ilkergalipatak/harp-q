"""Frozen fit/held proxy for HQPARY01; see docs/MISTRAL_MIDDLE_PARITY.md."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

from gguf.quants import Q4_K
import numpy as np
import torch

from budget_scope import cgroup
from harpq.integrity import sha256_file
from harpq.middle_parity import ParityFit, bins
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask
from screen_global_channels import inputs

CAT = Path("catalog.bin")
CODE = Path("code.f16")
CAT_PIN = "07b9b4cab58693265847ce9420b16b2713cc427e2db0fb2a1942decdb53b0696"
CODE_PIN = "8459f27dba6d448da13f534f35a3d658948d4c9b94b9e16fa091c8bd8553181f"
OLD_PIN = "c31c324ed20ecf10a811660877137b8f0f0cc25afbdfa52c65369b394f22da78"


def stripe(matrix, j):
    raw = matrix.data[j:j+128].reshape(-1, 144)
    scale, minimum = Q4_K.get_scale_min(raw[:, 4:16])
    offsets = minimum * raw[:, 2:4].copy().view("<f2").astype("f4")
    steps = scale * raw[:, :2].copy().view("<f2").astype("f4")
    pairs = raw[:, 16:].reshape(-1, 4, 1, 32)
    q = ((pairs >> np.array([0, 4], "u1").reshape(1, 1, 2, 1)) & 15).reshape(128, 128, 32)
    return raw, q, steps.reshape(128, 128), offsets.reshape(128, 128, 1)


def load_tables():
    assert sha256_file(CAT) == CAT_PIN and sha256_file(CODE) == CODE_PIN
    raw = CAT.read_bytes()
    magic, old_size, table_size = struct.unpack_from("<8sII", raw)
    assert magic == b"HQPARY01" and len(raw) == 12288 and table_size == 4096
    old = raw[80:80+old_size].ljust(8192, b"\0")
    table = raw[80+old_size:80+old_size+table_size]
    assert sha256(old).digest() == raw[16:48] == bytes.fromhex(OLD_PIN)
    assert sha256(table).digest() == raw[48:80] and not any(raw[80+old_size+table_size:])
    return (np.frombuffer(table, "<f2").astype("f4").reshape(32, 2, 8, 4),
            np.fromfile(CODE, "<f2").astype("f4").reshape(32, 2, 8))


def fit():
    cgroup(4)
    tables, codes = [], []
    for _, _, roles, mask in inputs():
        for matrix in roles:
            fit = ParityFit()
            for j in range(0, 14336, 256):
                _, q, s, _ = stripe(matrix, j)
                fit.add(q, s, ~mask.reshape(128, 32))
            table, code = fit.tables()
            tables.append(table)
            codes.append(code)
    old = Path(os.environ["LS"])/"learned/catalog.bin"
    assert sha256_file(old) == OLD_PIN
    raw = old.read_bytes()
    magic, m, c, l = struct.unpack_from("<8sIII", raw)
    used = 20+m+c+l
    assert magic == b"HQLAN001" and not any(raw[used:])
    table = np.stack(tables).astype("<f2").tobytes()
    body = (struct.pack("<8sII", b"HQPARY01", used, len(table))
            + sha256(raw).digest() + sha256(table).digest() + raw[:used] + table)
    assert len(body) <= 12288
    with CAT.open("xb") as f:
        f.write(body.ljust(12288, b"\0"))
    with CODE.open("xb") as f:
        f.write(np.stack(codes).astype("<f2").tobytes())
    load_tables()


def project():
    cg = cgroup(4)
    table, code = load_tables()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    errors = np.zeros((3, 32, 2))
    worst, checks = 0., 0
    def cu(a):
        return torch.from_numpy(a.copy()).cuda()
    with gpu_lock(gpu), torch.inference_mode():
        check_idle(gpu)
        verify_cuda_mask(gpu)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        for i, f, roles, mask in inputs():
            x = cu(np.fromfile(f, "<u2", offset=8388608).reshape(1024, 4096)).view(torch.bfloat16).float()
            unknown = ~mask.reshape(128, 32)
            for r, matrix in enumerate(roles):
                for j in range(128, 14336, 256):
                    raw, q, step, off = stripe(matrix, j)
                    s = step[..., None]
                    high = q >> 1
                    ctx = bins(high)[..., None]
                    for arm, pred in enumerate((.5, code[i, r][high], table[i, r][high, ctx])):
                        delta = np.where(unknown, pred-(q & 1), 0).astype("f4")
                        dy = x @ cu((s*delta).reshape(128, 4096)).T
                        errors[arm, i, r] += dy.double().square().sum().item()
                        if j == 128:
                            w = cu(Q4_K.dequantize_blocks(raw).reshape(128, 4096))
                            wh = cu((s*(q+delta)-off).reshape(128, 4096))
                            rel = float((x @ wh.T - x @ w.T - dy).norm()/dy.norm())
                            assert rel < .001
                            worst, checks = max(worst, rel), checks+1
    assert np.isfinite(errors).all() and checks == 192
    with Path("errors.npy").open("xb") as f:
        np.save(f, errors)
    gain = 100*(1-errors[2].sum(0)/errors[:2].sum(1))
    wins = (errors[2] < errors[:2].min(0)).sum(0)
    print(json.dumps(dict(scope=cg.name, checks=checks, worst=worst, gain=gain.tolist(),
                          wins=wins.tolist(), errors=sha256_file(Path("errors.npy")),
                          passed=bool((gain[0] >= 5).all() and (gain[1] > 0).all() and (wins >= 24).all()))))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions enabled")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("fit", "project"))
    {"fit": fit, "project": project}[ap.parse_args().stage]()
