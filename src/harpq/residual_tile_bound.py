"""Weight-space bound with free metadata and an omniscient residual allocator."""
import numpy as np


def optimum(errors, target, cap, parent, role_bytes, paired):
    """Each equal-cost purchase erases all error of that item, no other error."""
    e = np.asarray(errors, dtype=np.float64)
    if (e.ndim < 2 or e.shape[-1] != 2 or not e.size or not np.isfinite(e).all()
            or np.any(e < 0) or not np.isfinite(target) or target < 0
            or any(type(n) != int for n in (cap, parent, role_bytes))
            or not 0 <= parent <= cap or role_bytes <= 0 or type(paired) != bool):
        raise ValueError("invalid role errors, target, or payload budget")
    costs = e.sum(axis=-1) if paired else e
    unit = role_bytes * (2 if paired else 1)
    order = np.argsort(-costs.ravel(), kind="stable")
    count = min((cap-parent)//unit, order.size)
    unpaid = np.ones(order.size, dtype=bool)
    unpaid[order[:count]] = False
    unpaid = unpaid.reshape(costs.shape)
    residual = (e * (unpaid[..., None] if paired else unpaid)).reshape(-1, 2).sum(axis=0)
    # Accumulate the cheapest unpaid items directly, avoiding total minus two
    # nearly equal floats. The zero-length unpaid suffix always costs zero.
    tails = np.r_[0., np.cumsum(costs.ravel()[order[::-1]])]
    minimum = int(order.size - np.searchsorted(tails, target, side="right") + 1)
    return {"count": int(count), "remaining": residual.tolist(),
            "min_count": minimum, "min_payload": parent + minimum*unit}
