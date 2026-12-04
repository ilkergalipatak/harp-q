"""Causal same-price swaps against named, unspent future rights in a fixed mask."""
import numpy as np


def calibrate(power, error):
    x, y = (np.asarray(v, dtype=np.float64) for v in (power, error))
    if (x.ndim != 3 or x.shape != y.shape or min(x.shape) < 1 or
            any(not np.isfinite(v).all() or (v < 0).any() for v in (x, y))):
        raise ValueError("invalid old calibration observations")
    ratios = np.divide(y, x, out=np.zeros_like(y), where=x > 0)
    return (np.quantile(ratios, .25, axis=0, method="lower"),
            np.quantile(y, .75, axis=0, method="higher"))


class ExchangeBuyer:
    def __init__(self, lower, cost, fixed, positions):
        self.lower, self.cost = (np.array(v, dtype=np.float64, copy=True) for v in (lower, cost))
        self.fixed = np.array(fixed, copy=True)
        if (self.fixed.ndim != 2 or self.fixed.dtype != bool or min(self.fixed.shape) < 1
                or self.fixed.size > np.iinfo(np.int32).max or type(positions) is not int or positions < 1
                or any(v.shape != self.fixed.shape or not np.isfinite(v).all() or (v < 0).any()
                       for v in (self.lower, self.cost))):
            raise ValueError("invalid sealed exchange geometry")
        self.rights = np.tile(self.fixed.ravel(), (positions, 1))
        self.debits = np.full((positions, *self.fixed.shape), -1, dtype="<i4")
        self.layer = 0

    def commit(self, layer, paid_power):
        power = np.asarray(paid_power, dtype=np.float64)
        layers, groups = self.fixed.shape
        if (type(layer) is not int or layer != self.layer or not 0 <= layer < layers
                or power.shape != (len(self.rights), groups)
                or not np.isfinite(power).all() or (power < 0).any()):
            raise ValueError("expected only the next paid layer")
        ids = np.arange(self.fixed.size)
        future = ids[(ids//groups > layer) & ((ids//groups-layer) % 2 == 0) & self.fixed.ravel()]
        future = future[np.argsort(self.cost.ravel()[future], kind="stable")]
        local = np.flatnonzero(~self.fixed[layer])
        values = power * self.lower[layer]
        result = self.rights[:, layer*groups:(layer+1)*groups].copy()
        for t in range(len(result)):
            bids = local[np.argsort(-values[t, local], kind="stable")]
            donors = future[self.rights[t, future]]
            for j, donor in zip(bids, donors):
                if values[t, j] <= self.cost.ravel()[donor]:
                    break
                self.rights[t, donor] = False
                self.debits[t, layer, j] = donor
                result[t, j] = True
        self.layer += 1
        return result


def verify_ledger(fixed, masks, debits):
    f, m, d = map(np.asarray, (fixed, masks, debits))
    if (f.ndim != 2 or m.ndim != 3 or m.shape != d.shape or m.shape[1:] != f.shape
            or m.dtype != bool or f.dtype != bool or d.dtype.kind != "i"
            or (d < -1).any() or (d >= f.size).any() or not np.array_equal(d >= 0, m & ~f)):
        raise ValueError("exchange ledger does not describe additions")
    g = f.shape[1]
    for bought, ledger in zip(m, d, strict=True):
        bidders = np.flatnonzero(ledger.ravel() >= 0)
        donors = ledger.ravel()[bidders]
        advance = donors//g - bidders//g
        if ((advance <= 0).any() or (advance % 2).any()
                or not np.array_equal(np.sort(donors), np.flatnonzero(f & ~bought))):
            raise ValueError("missing, reused or wrong-family donor")
