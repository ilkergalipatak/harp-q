"""G35: output-space (down_proj) magnitude, direction and linear-oracle analysis for G34 swaps."""
import numpy as np

from .odd_swap_probe import NLL_EPS, SSE_EPS


def down_swap_features(delta_d, delta_r, h_skip, y_mlp, grad=None):
    """Compute output-space swap diagnostics for paired donor/receiver perturbations.

    delta_d: W_down[:, d] @ (z_low_d - z_high_d), shape (..., D)
    delta_r: W_down[:, r] @ (z_high_r - z_low_r), shape (..., D)
    h_skip:  post-attention residual before MLP addition, shape (..., D)
    y_mlp:   fixed-path MLP output W_down @ z_fixed, shape (..., D)
    grad:    optional d(NLL)/d(h_out) at the layer output, shape (..., D)
    """
    dd, dr, hs, ym = (np.asarray(v, dtype="f8") for v in (delta_d, delta_r, h_skip, y_mlp))
    if not (dd.shape == dr.shape == hs.shape == ym.shape) or dd.ndim < 1 or dd.shape[-1] == 0:
        raise ValueError("mismatched or empty output-space tensors")
    if any(not np.isfinite(v).all() for v in (dd, dr, hs, ym)):
        raise ValueError("non-finite output-space tensor")
    h_out = hs + ym
    norm_d2 = np.sum(dd * dd, axis=-1)
    norm_r2 = np.sum(dr * dr, axis=-1)
    cross = 2.0 * np.sum(dd * dr, axis=-1)
    dy = dd + dr
    dy_norm2 = np.sum(dy * dy, axis=-1)
    h_norm2 = np.sum(h_out * h_out, axis=-1)
    out = {
        "down_sse": norm_d2 - norm_r2,
        "down_norm_d2": norm_d2,
        "down_norm_r2": norm_r2,
        "down_cross": cross,
        "down_joint_norm2": dy_norm2,
        "down_rel_sse": np.divide(
            norm_d2 - norm_r2, h_norm2, out=np.zeros_like(norm_d2), where=h_norm2 > 0
        ),
        "resid_delta_norm2": 2.0 * np.sum(h_out * dy, axis=-1) + dy_norm2,
        "mlp_proj": np.sum(ym * dy, axis=-1),
        "skip_proj": np.sum(hs * dy, axis=-1),
    }
    if grad is not None:
        g = np.asarray(grad, dtype="f8")
        if g.shape != dd.shape or not np.isfinite(g).all():
            raise ValueError("invalid gradient tensor")
        out["grad_dot"] = np.sum(g * dy, axis=-1)
        out["grad_dot_d"] = np.sum(g * dd, axis=-1)
        out["grad_dot_r"] = np.sum(g * dr, axis=-1)
    return out


def auroc(scores, labels):
    """Exact tie-aware Mann-Whitney AUROC without external dependencies."""
    s = np.asarray(scores, dtype="f8").ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    if s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError("invalid scores or labels for AUROC")
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    # Average ranks (1-based) for tied values.
    ranks = np.empty(len(s), dtype="f8")
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _pearson(x, y):
    xf = x.astype("f8").ravel()
    yf = y.astype("f8").ravel()
    xc = xf - xf.mean()
    yc = yf - yf.mean()
    den = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if den == 0.0:
        return None
    return float((xc * yc).sum() / den)


def evaluate_signal(signal, delta_nll, eps=SSE_EPS, nll_eps=NLL_EPS):
    """Evaluate how well a scalar swap signal separates delta_nll sign and magnitude.

    Convention: negative signal predicts NLL improvement (delta_nll < 0);
    positive signal predicts NLL degradation (delta_nll > 0).
    """
    s = np.asarray(signal, dtype="f8")
    n = np.asarray(delta_nll, dtype="f8")
    if s.shape != n.shape or s.ndim != 3 or not np.isfinite(s).all() or not np.isfinite(n).all():
        raise ValueError("expected paired finite (case, position, history) arrays")
    pred_better = s < -eps
    pred_worse = s > eps
    nll_worse = n > nll_eps
    nll_better = n < -nll_eps
    nll_tie = np.abs(n) <= nll_eps

    opposite = pred_better & nll_worse
    agree_better = pred_better & nll_better
    decisive = (pred_better | pred_worse) & (nll_better | nll_worse)
    decisive_match = (pred_better & nll_better) | (pred_worse & nll_worse)

    # Case-mean correlation (across the 73 pairs)
    case_s = s.mean(axis=(1, 2))
    case_n = n.mean(axis=(1, 2))

    # Decisive-label AUROC: score should rank nll_worse above nll_better
    nll_decisive = nll_better | nll_worse
    auc = auroc(s[nll_decisive], nll_worse[nll_decisive]) if nll_decisive.any() else None

    nb = int(pred_better.sum())
    nd = int(decisive.sum())
    return {
        "n_total": int(s.size),
        "pred_better": nb,
        "opposite_given_better": int(opposite.sum()),
        "opposite_rate": float(opposite.sum() / nb) if nb else None,
        "agree_better_rate": float(agree_better.sum() / nb) if nb else None,
        "neutral_given_better": int((pred_better & nll_tie).sum()),
        "mean_nll_given_better": float(n[pred_better].mean()) if nb else None,
        "decisive_count": nd,
        "decisive_sign_accuracy": float(decisive_match.sum() / nd) if nd else None,
        "decisive_auroc": auc,
        "pearson_token": _pearson(s, n),
        "pearson_case_mean": _pearson(case_s, case_n),
    }
