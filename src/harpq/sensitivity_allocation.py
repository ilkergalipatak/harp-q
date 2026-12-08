"""Exact budget allocation for Mistral progressive gate/up packet masks."""
from __future__ import annotations

from hashlib import sha256
import numpy as np

EVEN_PRICE = 987136
ODD_PRICE = 1101824
DEFAULT_CAP = 229462016
DEFAULT_QUOTAS = (84, 133)


def canonical_prices(layers: int = 32, groups: int = 14) -> np.ndarray:
    if layers < 2 or layers % 2 != 0 or groups < 1:
        raise ValueError("expected positive even layer count and positive group count")
    row = np.where((np.arange(layers) % 2) == 0, EVEN_PRICE, ODD_PRICE).astype(np.int64)
    return np.broadcast_to(row[:, None], (layers, groups)).copy()


def _validate_scores(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype="f8")
    if s.ndim != 2 or s.shape[0] < 2 or s.shape[0] % 2 != 0 or s.shape[1] < 1:
        raise ValueError("scores must be 2D with positive even layer count")
    if not np.isfinite(s).all() or (s < 0).any():
        raise ValueError("scores must be finite and nonnegative")
    return s


def allocate_protected(scores: np.ndarray, quotas: tuple[int, int] = DEFAULT_QUOTAS) -> np.ndarray:
    """Exact stable top-k within each parity family (non-transferable even/odd quotas)."""
    s = _validate_scores(scores)
    if len(quotas) != 2:
        raise ValueError("expected (even_quota, odd_quota)")
    mask = np.zeros(s.shape, dtype=bool)
    half_size = (s.shape[0] // 2) * s.shape[1]
    for parity, q in enumerate(quotas):
        if type(q) is not int or not 0 <= q <= half_size:
            raise ValueError("quota out of range")
        flat = s[parity::2].ravel()
        take = np.zeros(half_size, dtype=bool)
        if q > 0:
            order = np.argsort(-flat, kind="stable")[:q]
            take[order] = True
        mask[parity::2] = take.reshape(-1, s.shape[1])
    return mask


def allocate_exact_two_price(
    scores: np.ndarray,
    prices: np.ndarray | None = None,
    cap: int = DEFAULT_CAP,
) -> np.ndarray:
    """Globally optimal 0-1 knapsack when all even layers share one price and all odd layers share one price."""
    s = _validate_scores(scores)
    p = canonical_prices(*s.shape) if prices is None else np.asarray(prices, dtype=np.int64)
    if p.shape != s.shape or (p <= 0).any():
        raise ValueError("invalid price grid")
    if not ((p[0::2] == p[0, 0]).all() and (p[1::2] == p[1, 0]).all()):
        raise ValueError("expected uniform even-layer price and uniform odd-layer price")
    if type(cap) is not int or cap < 0:
        raise ValueError("cap must be a nonnegative integer")

    pe, po = int(p[0, 0]), int(p[1, 0])
    even_flat = s[0::2].ravel()
    odd_flat = s[1::2].ravel()
    even_ord = np.argsort(-even_flat, kind="stable")
    odd_ord = np.argsort(-odd_flat, kind="stable")
    even_pref = np.concatenate(([0.0], np.cumsum(even_flat[even_ord])))
    odd_pref = np.concatenate(([0.0], np.cumsum(odd_flat[odd_ord])))

    best_val = -1.0
    best_pair = (0, 0)
    best_cost = 0
    max_odd = min(len(odd_flat), cap // po)
    for ko in range(max_odd + 1):
        rem = cap - ko * po
        ke = min(len(even_flat), rem // pe)
        val = float(odd_pref[ko] + even_pref[ke])
        cost = ko * po + ke * pe
        # Tie-break deterministically: higher value, then lower cost, then more odd upgrades
        if (val > best_val + 1e-15) or (
            abs(val - best_val) <= 1e-15 and (cost < best_cost or (cost == best_cost and ko > best_pair[1]))
        ):
            best_val = val
            best_pair = (ke, ko)
            best_cost = cost

    ke, ko = best_pair
    mask = np.zeros(s.shape, dtype=bool)
    e_take = np.zeros(len(even_flat), dtype=bool)
    o_take = np.zeros(len(odd_flat), dtype=bool)
    if ke > 0:
        e_take[even_ord[:ke]] = True
    if ko > 0:
        o_take[odd_ord[:ko]] = True
    mask[0::2] = e_take.reshape(-1, s.shape[1])
    mask[1::2] = o_take.reshape(-1, s.shape[1])
    assert int(p[mask].sum()) == best_cost <= cap
    return mask


def mask_summary(mask: np.ndarray, prices: np.ndarray | None = None, cap: int = DEFAULT_CAP) -> dict:
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.shape[0] % 2 != 0:
        raise ValueError("invalid boolean mask")
    p = canonical_prices(*m.shape) if prices is None else np.asarray(prices, dtype=np.int64)
    if p.shape != m.shape:
        raise ValueError("price shape mismatch")
    cost = int(p[m].sum())
    if cost > cap:
        raise ValueError(f"mask cost {cost} exceeds cap {cap}")
    return {
        "even_count": int(m[0::2].sum()),
        "odd_count": int(m[1::2].sum()),
        "total_groups": int(m.sum()),
        "marginal_bytes": cost,
        "spare_bytes": int(cap - cost),
        "per_layer_counts": [int(m[i].sum()) for i in range(m.shape[0])],
        "mask_sha256": sha256(np.ascontiguousarray(m, dtype=np.bool_).tobytes()).hexdigest(),
    }


def compare_paired_documents(
    base_loss: np.ndarray,
    cand_loss: np.ndarray,
    *,
    seed: int = 620437,
    n_draws: int = 10000,
) -> dict:
    """Paired document-level NLL comparison with bootstrap 95% CI and two-half consistency."""
    b = np.asarray(base_loss, dtype="f8")
    c = np.asarray(cand_loss, dtype="f8")
    if (
        b.ndim != 2
        or c.shape != b.shape
        or b.shape[0] < 2
        or b.shape[0] % 2 != 0
        or b.shape[1] < 1
        or not np.isfinite(b).all()
        or not np.isfinite(c).all()
        or b.min() < 0
        or c.min() < 0
    ):
        raise ValueError("expected paired finite nonnegative (docs, targets) arrays with even doc count")
    n_docs = b.shape[0]
    d = (c - b).mean(axis=1)
    draws = np.random.default_rng(seed).integers(n_docs, size=(n_draws, n_docs))
    ci = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
    halves = d.reshape(2, n_docs // 2).mean(axis=1)
    mean_d = float(d.mean())
    return {
        "n_docs": int(n_docs),
        "targets_per_doc": int(b.shape[1]),
        "total_targets": int(b.size),
        "base_nll": float(b.mean()),
        "cand_nll": float(c.mean()),
        "base_ppl": float(np.exp(b.mean())),
        "cand_ppl": float(np.exp(c.mean())),
        "delta_nll": mean_d,
        "relative_ppl": float(np.expm1(mean_d)),
        "ci95": [float(ci[0]), float(ci[1])],
        "relative_ppl_ci95": [float(np.expm1(ci[0])), float(np.expm1(ci[1]))],
        "halves": [float(halves[0]), float(halves[1])],
        "better_docs": int(np.sum(d < 0)),
        "worse_docs": int(np.sum(d > 0)),
        "per_doc": [float(v) for v in d],
        "confirmed": bool(ci[1] < 0.0 and max(halves) < 0.0),
    }
