"""G33 score-blind cohort, parity control and paired document statistics."""
import numpy as np

try:
    from .protected_documents import ranked_articles
except ImportError:  # Archived workers run a flat, checksum-bound source tree.
    from protected_documents import ranked_articles


def next_panel(source, pins, previous):
    remaining, used = dict(pins), set()
    n = len(previous[0][0])
    for rows, hashes in previous:
        if (len(rows) != n or ranked_articles(source, remaining, n) != rows
                or [remaining[r] for r in rows] != hashes or used.intersection(hashes)):
            raise ValueError("old panel did not replay")
        used.update(hashes)
        for r in rows:
            del remaining[r]
    result = ranked_articles(source, remaining, n)
    if used.intersection(remaining[r] for r in result):
        raise ValueError("content repeats a previous panel; no redraw")
    return result


def select(arm, layer, fixed, buyer, energy):
    if arm == "hybrid":
        choices = buyer.commit(layer, energy)
        if layer % 2:
            return choices
    elif arm != "fixed":
        raise ValueError("unknown policy")
    return np.broadcast_to(fixed[layer], energy.shape).copy()


def compare(fixed, hybrid):
    for x in (fixed, hybrid):
        if x.shape != (16, 63) or not np.isfinite(x).all() or x.min() < 0:
            raise ValueError("invalid NLL panel")
    d = (hybrid-fixed).mean(axis=1)
    draws = np.random.default_rng(620433).integers(16, size=(10000,16))
    ci = np.quantile(d[draws].mean(axis=1), [.025,.975])
    halves = d.reshape(2,8).mean(1)
    return dict(fixed_nll=float(fixed.mean()), hybrid_nll=float(hybrid.mean()),
                fixed_ppl=float(np.exp(fixed.mean())), hybrid_ppl=float(np.exp(hybrid.mean())),
                delta_nll=float(d.mean()), relative_ppl=float(np.expm1(d.mean())),
                ci95=ci.tolist(), halves=halves.tolist(), better_docs=int(sum(d<0)),
                per_doc=d.tolist(), confirmed=bool(ci[1]<0 and max(halves)<0))
