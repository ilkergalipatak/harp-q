"""Layer-causal packet purchases with nontransferable even/odd token budgets."""
import numpy as np


def protected_step(paid_now, future_fit, remaining):
    """Commit one layer; future observations are deliberately not arguments."""
    now, future = np.asarray(paid_now, dtype="f8"), np.asarray(future_fit, dtype="f8")
    if now.ndim != 1 or not now.size or future.ndim != 2 or future.shape[1] != now.size:
        raise ValueError("expected a current group vector and later same-family fit rows")
    values = np.concatenate((now, future.ravel()))
    if (type(remaining) is not int or not 0 <= remaining <= values.size
            or not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError("invalid protected quota or gain")
    # At a common price a stable top-k is exact. Equal gains favor the
    # lower physical layer/group; zero-gain ties still spend the fixed quota.
    order = np.argsort(-values, kind="stable")[:remaining]
    take = np.zeros(now.size, dtype=bool)
    take[order[order < now.size]] = True
    return take


def protected_buy(fit, observed, quotas):
    """Replay one token, in layer order, without borrowing from the other family."""
    fit, obs = np.asarray(fit), np.asarray(observed)
    if fit.ndim != 2 or fit.shape != obs.shape or min(fit.shape) == 0 or len(quotas) != 2:
        raise ValueError("invalid layer/group grid or quota pair")
    left = list(quotas)
    if any(type(q) is not int or not 0 <= q <= fit[p::2].size for p, q in enumerate(left)):
        raise ValueError("unspendable family quota")
    mask = np.empty(fit.shape, dtype=bool)
    for layer in range(len(fit)):
        p = layer % 2
        mask[layer] = protected_step(obs[layer], fit[layer+2::2], left[p])
        left[p] -= int(mask[layer].sum())
    if left != [0, 0]:
        raise RuntimeError("unspent protected quota")
    return mask


class LayerBuyer:
    """Independent per-token budgets; accept exactly one current paid layer at a time."""
    def __init__(self, gain, energy, quotas, positions):
        self.gain, self.energy = (np.array(v, dtype="f8", copy=True) for v in (gain, energy))
        if (self.gain.ndim != 2 or self.gain.shape != self.energy.shape
                or self.gain.shape[0] < 2 or not self.gain.shape[1]
                or any(not np.isfinite(v).all() or (v < 0).any() for v in (self.gain, self.energy))
                or type(positions) is not int or positions < 1 or len(quotas) != 2
                or any(type(q) is not int or not 0 <= q <= self.gain[p::2].size
                       for p, q in enumerate(quotas))):
            raise ValueError("invalid fit grid or budget")
        self.left = np.tile(np.array(quotas, dtype="i8"), (positions, 1))
        self.layer = 0

    def commit(self, layer, paid_energy):
        paid = np.asarray(paid_energy, dtype="f8")
        if (type(layer) is not int or layer != self.layer or layer >= len(self.gain)
                or paid.shape != (len(self.left), self.gain.shape[1])
                or not np.isfinite(paid).all() or (paid < 0).any()):
            raise ValueError("expected the next complete paid layer")
        mean = self.energy[layer]
        now = self.gain[layer] * np.divide(paid, mean, out=np.ones_like(paid), where=mean != 0)
        family = layer % 2
        future = self.gain[layer+2::2]
        mask = np.stack([protected_step(row, future, int(left))
                         for row, left in zip(now, self.left[:, family], strict=True)])
        self.left[:, family] -= mask.sum(axis=1)
        self.layer += 1
        return mask

    def finish(self):
        if self.layer != len(self.gain) or self.left.any():
            raise ValueError("incomplete layer stream or unspent budget")


def evaluate(errors, fixed, picks, quotas):
    """Score frozen masks, never use this evaluator to construct a prediction."""
    x, f, m = np.asarray(errors, dtype="f8"), np.asarray(fixed), np.asarray(picks)
    if (x.ndim != 3 or m.shape != x.shape or f.shape != x.shape[1:] or len(x) % 2 or not len(x)
            or x.shape[1] < 2 or not x.shape[2] or m.dtype != bool or f.dtype != bool
            or len(quotas) != 2 or not np.isfinite(x).all() or (x < 0).any()):
        raise ValueError("invalid paired local-error panel")
    oracle = 0.
    for p, q in enumerate(quotas):
        if (type(q) is not int or f[p::2].sum() != q
                or not (m[:, p::2].sum((1, 2)) == q).all()):
            raise ValueError("protected count mismatch")
        v = x[:, p::2].reshape(len(x), -1)
        oracle += float(np.sort(v, axis=1)[:, :v.shape[1]-q].sum())
    a, b = np.where(f, 0., x).sum(2), np.where(m, 0., x).sum(2)
    def gain(base, candidate):
        den = float(base.sum())
        if den <= 0:
            raise ValueError("no comparable unpaid error in subgroup")
        return float(1-candidate.sum()/den)
    half = len(x)//2
    halves = [gain(a[i:i+half], b[i:i+half]) for i in (0, half)]
    parity = [gain(a[:, p::2], b[:, p::2]) for p in range(2)]
    if oracle > min(a.sum(), b.sum()) + 1e-11*max(1., oracle):
        raise ValueError("conditional oracle exceeds a feasible mask")
    return {"fixed": float(a.sum()), "candidate": float(b.sum()), "oracle": oracle,
            "halves": halves, "parity": parity, "gain": gain(a, b),
            "pass": min(halves) >= .05 and min(parity) >= 0.}
