"""Frozen nested price ladder; no per-window information enters packet selection."""
import numpy as np

from .recoverable_pairs import purchase

COUNTS = (1904, 2464, 3024, 3584)
PANEL = "9919316b113faac5f6605db6ae59653c3f1b1f5315a8353c4d8234cc9af667b1"
SEAL = "da51371616b8eccbc704f077b77af2e36c39445ae627d723dae3978f8a57aa3b"
PHASE_SEAL = "f214185fe9df1e4d9de8703cf3ca051d137cd1379af8fa8c146efbfca56678d8"


def eof_padding(offset, requested, returned, size):
    """Ignore non-file bytes only in the very last requested page."""
    if (offset < 0 or offset % 4096 or requested <= 0 or requested % 4096
            or not 0 < returned <= requested or offset+returned > size):
        raise ValueError("invalid direct-read extent")
    missing = requested-returned
    if missing and (missing >= 4096 or offset+returned != size):
        raise ValueError("short read before the end of the physical file")
    return missing


def masks():
    active = purchase(np.zeros((32,112)))["stride"]
    unpaid = [np.flatnonzero(~row) for row in active]
    result = {COUNTS[0]: active.copy()}
    n = COUNTS[0]
    for t in range(max(map(len, unpaid))):
        for j in range(32):
            i = (5*j) % 32
            missing = unpaid[i]
            if t >= len(missing):
                continue
            active[i, missing[17*t % len(missing)]] = True
            n += 1
            if n in COUNTS:
                result[n] = active.copy()
    return result


def compare(candidate, reference):
    a, b = [np.asarray(x, dtype="f8") for x in (candidate, reference)]
    if any(x.shape != (64,) or not np.isfinite(x).all() or x.min() < 0 for x in (a,b)):
        raise ValueError("expected 64 paired finite nonnegative per-history losses")
    diff = a-b
    draws = np.random.default_rng(620735).integers(64,size=(10000,64))
    def pct(x):
        return float(100*np.expm1(x))
    halves = [pct(x.mean()) for x in np.split(diff,2)]
    upper = pct(np.quantile(diff[draws].mean(1), .95))
    return dict(ppl=float(np.exp(a.mean())), point_pct=pct(diff.mean()), halves=halves,
                upper_pct=upper, within_margin=max(upper,*halves)<=1.)


def phases():
    original = masks()[1904]
    return original, np.roll(original,1,axis=1)


def oracle(first,second,reference):
    original = compare(first,reference)
    shifted = compare(second,reference)
    a,b = np.asarray(first),np.asarray(second)
    return dict(first=original,second=shifted,oracle=compare(np.minimum(a,b),reference),
                selected_new=int((b<a).sum()))
