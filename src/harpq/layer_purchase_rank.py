"""Frozen analysis of matched Mistral layer purchases, not a runtime predictor."""
import numpy as np


def _loss(x, shape):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("expected finite, nonnegative per-history losses")
    return a


def _gains(grid):
    x = _loss(grid, (34, 32))
    return x[0] - x[2:]


def choose(fit):
    mu = _gains(fit).mean(axis=1)
    return dict(top=np.argsort(-mu, kind="stable")[:8].tolist(),
                bottom=np.argsort(mu, kind="stable")[:8].tolist())


def _paired(d):
    rng = np.random.default_rng(620732)
    draws = rng.integers(32, size=(10000, 32))
    lo, hi = np.quantile(d[draws].mean(axis=1), [.05, .95])
    return dict(mean=float(d.mean()), lower=float(lo), upper=float(hi),
                halves=[float(a.mean()) for a in np.split(d, 2)])


def _midranks(a):
    dif = a[:, None] - a
    return (dif > 0).sum(axis=1) + .5*((dif == 0).sum(axis=1)-1)


def singleton_gate(fit, held):
    placement = choose(fit)
    gains = _gains(held)
    x, y = [_midranks(a.mean(axis=1)) for a in (_gains(fit), gains)]
    rho = float(np.corrcoef(x,y)[0,1]) if np.ptp(x) and np.ptp(y) else None
    effect = _paired(gains[placement["top"]].mean(axis=0) - gains[placement["bottom"]].mean(axis=0))
    passed = rho is not None and rho >= .5 and min(effect["lower"], *effect["halves"]) > 0
    return {**placement, "rho":rho, "top_minus_bottom_nats":effect, "pass":passed}


def joint_gate(rows):
    if set(rows) != {"top", "bottom", "stride", "base", "full"}:
        raise ValueError("missing or unknown joint arm")
    x = {k:_loss(v,(32,)) for k,v in rows.items()}
    effects = {k:_paired(x["top"] - v) for k,v in x.items() if k != "top"}
    passed = all(max(effects[k]["upper"], *effects[k]["halves"]) < 0 for k in ("base","stride"))
    return {"pass":passed, "top_minus_control_nats":effects,
            "ppl":{k:float(np.exp(v.mean())) for k,v in x.items()}}


def check_reads(records, paid, children):
    paid = list(paid)
    if (len(children) != 32 or len(set(paid)) != len(paid) or
            any(type(i) != int or not 0 <= i < 32 for i in paid) or
            any(not 1 <= n <= 112 for n in children)):
        raise ValueError("wrong layer geometry or request plan")
    expected = [[i, 37617664, 14680064 if i in paid else 0, int(children[i]) if i in paid else 0]
                for i in range(32)]
    if records != expected:
        raise ValueError("paid-layer request ledger mismatch")
    return len(paid)*14680064
