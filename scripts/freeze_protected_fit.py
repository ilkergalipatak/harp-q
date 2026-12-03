"""Export G03's calibration-only inputs; no new document, held error, or mask is scored."""
import json
import os
from pathlib import Path

import numpy as np
from middle_budget import alloc
from screen_paid_quota import checked, digest, inputs

FIT = "4c7478f52d2a16120d11583338e0d437c088b172be99f110adc3c563e1e35bf5"


def export(archive, out):
    _, _, prices = inputs()  # Check source-file hashes, including archived arrays before slicing.
    fit = checked(archive/"fit.json", FIT)
    if digest(archive/"fixed.npy") != fit["pins"]["fixed"]:
        raise ValueError("changed original fixed comparator")
    fixed = np.load(archive/"fixed.npy", allow_pickle=False)
    gains = np.load("errors.npy", mmap_mode="r", allow_pickle=False)[:, :1024].mean(axis=1)
    energy = np.load("scores.npy", mmap_mode="r", allow_pickle=False)[:, :1024].mean(axis=1)
    cap = 229462016
    if (fixed.shape != (32, 14) or fixed.dtype != bool or prices.shape != fixed.shape
            or not (prices[::2] == 987136).all() or not (prices[1::2] == 1101824).all()
            or not np.isfinite(energy).all() or (energy < 0).any()
            or [int(fixed[p::2].sum()) for p in range(2)] != [84, 133]
            or fit["fixed_price"] != cap or prices[fixed].sum() != cap
            or not np.array_equal(alloc(prices.ravel(), gains.ravel(), cap), fixed.ravel())):
        raise ValueError("different G03 fit geometry, tariffs or optimum")
    arrays = dict(gain=gains, energy=energy, fixed=fixed, price=prices)
    pins = {}
    out.mkdir(mode=0o700)
    for name, x in arrays.items():
        file = out/(name+".npy")
        with file.open("xb") as dest:
            np.save(dest, x, allow_pickle=False)
        pins[name] = digest(file)
    rec = dict(calibration_fit=FIT, positions=1024, quotas=[84, 133], marginal_cap=cap, arrays=pins)
    with (out/"fit.json").open("x") as dst:
        json.dump(rec, dst, sort_keys=True, allow_nan=False)
    print(digest(out/"fit.json"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("historical input authentication requires assertions")
    export(Path(os.environ["FROZEN_QUOTA"]), Path(__file__).resolve().parent/"fit")
