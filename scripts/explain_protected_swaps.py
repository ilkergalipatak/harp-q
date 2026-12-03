"""Post-mortem only: attribute an existing mask. No tokenizer, selector or alternative mask."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


def attribute(x, f, m, document_size):
    """One equal-price family. Cells are [family layer, group, drops, adds, lost, saved]."""
    if (x.ndim != 3 or x.shape != m.shape or x.shape[1:] != f.shape
            or f.dtype != bool or m.dtype != bool or not np.isfinite(x).all() or (x < 0).any()
            or not len(x) or document_size < 1 or len(x) % document_size
            or not (m.sum((1, 2)) == f.sum()).all()):
        raise ValueError("invalid aligned, equal-quota family")
    drop, add = f & ~m, m & ~f
    lost, saved = x * drop, x * add
    fixed, candidate = x * ~f, x * ~m
    delta = (candidate-fixed).sum(2, dtype="f8")
    np.testing.assert_allclose(delta, (lost-saved).sum(2), rtol=1e-12, atol=1e-12)
    # With k buys in a layer, even perfect foresight must pay its G-k smallest errors.
    ascending = np.sort(x, axis=2)
    rank = np.arange(x.shape[2])
    def floor(mask):
        return np.sum(ascending * (rank < (x.shape[2]-mask.sum(-1))[..., None]), axis=2)
    cf, cm = floor(f), floor(m)
    if np.any(cf > fixed.sum(2)+1e-10) or np.any(cm > candidate.sum(2)+1e-10):
        raise ValueError("infeasible count floor")
    def docs(a):
        return a.reshape(-1, document_size, a.shape[1]).sum((1, 2)).tolist()
    by_token = delta.sum(1)
    return dict(fixed=float(fixed.sum()), candidate=float(candidate.sum()),
                floor_fixed=float(cf.sum()), floor_candidate=float(cm.sum()),
                lost=float(lost.sum()), saved=float(saved.sum()), drop_n=int(drop.sum()),
                add_n=int(add.sum()), documents_delta=docs(delta), documents_fixed=docs(fixed.sum(2)),
                documents_floor_shift=docs(cm-cf), fixed_counts=f.sum(1).tolist(),
                rank_gap_by_layer=(candidate.sum(2)-cm).sum(0).tolist(),
                token_signs_worse_better_equal=[int(t.sum()) for t in
                                               (by_token > 0, by_token < 0, by_token == 0)],
                cells=[
                    [i, j, int(drop[:, i, j].sum()), int(add[:, i, j].sum()),
                     float(lost[:, i, j].sum()), float(saved[:, i, j].sum())]
                    for i, j in np.ndindex(f.shape)],
                min_cross_layer_swaps=int(np.maximum(m.sum(2)-f.sum(1), 0).sum()))


def checked(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError(f"wrong digest: {path.name}")
    return data


def run(screen, fit):
    audit_pin = "08f1407813fc7e6c5c534000b22cce39f1b56d214160850d62ce50b80bdf5ffb"
    audit = json.loads(checked(screen / "audit.json", audit_pin))
    policy = json.loads(checked(screen / "policy.json", audit["policy"]))
    error = json.loads(checked(screen / "error.json", audit["error"]))
    arrays = json.loads(checked(fit / "fit.json", audit["fit"]))["arrays"]
    def array(path, pin):
        return np.load(BytesIO(checked(path, pin)), allow_pickle=False)
    x = array(screen / "error.npy", error["errors"])
    m = array(screen / "mask.npy", policy["mask"])
    f, price = (array(fit / (k+".npy"), arrays[k]) for k in ("fixed", "price"))
    if (m.shape != (1024, 32, 14) or x.shape != m.shape or f.shape != m.shape[1:]
            or price.shape != f.shape or not (price[::2] == 987136).all()
            or not (price[1::2] == 1101824).all() or (f[::2].sum(), f[1::2].sum()) != (84, 133)
            or not (m[:, ::2].sum((1, 2)) == 84).all()
            or not ((m * price).sum((1, 2)) == audit["bytes_per_position"]).all()):
        raise ValueError("not the G30 panel at the recorded prices")
    a = attribute(x[:, ::2], f[::2], m[:, ::2], 64)
    for cell in a["cells"]:
        cell[0] *= 2  # physical layer number
    np.testing.assert_allclose(1-a["candidate"]/a["fixed"], audit["decision"]["parity"][0],
                               rtol=1e-12, atol=1e-14)
    return dict(a, audit_sha256=audit_pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("fit", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.screen, args.fit), sort_keys=True, allow_nan=False))
