"""Compare observed Mixtral top-2 decisions, separately from expert payload reads."""
import numpy as np


def _pair(pair):
    a = np.asarray(pair)
    if (a.shape != (2,) or not np.issubdtype(a.dtype, np.integer)
            or a.min() < 0 or a.max() > 7 or a[0] == a[1]):
        raise ValueError('invalid observed expert pair')
    return tuple(map(int, a))


def _ranked(scores, pair):
    z = np.asarray(scores, dtype=np.float64)
    pair = _pair(pair)
    if z.shape != (8,) or not np.isfinite(z).all():
        raise ValueError('invalid router logits')
    ranked = np.sort(z)[::-1]
    if not np.array_equal(z[list(pair)], ranked[:2]):
        raise ValueError('observed ordered pair disagrees with logits')
    return z, pair, ranked


def classify(source_scores, source_pair, actual_scores, actual_pair):
    """Preserve the router's tie choice, not a second sort's arbitrary ordering."""
    z, src, ranked = _ranked(source_scores, source_pair)
    y, dst, _ = _ranked(actual_scores, actual_pair)
    added, lost = sorted(set(dst) - set(src)), sorted(set(src) - set(dst))
    kind = ('two' if len(added) == 2 else 'one') if added else ('same' if src == dst else 'swap')
    return dict(change=kind, added=added, lost=lost, gap12=float(ranked[0]-ranked[1]),
                gap23=float(ranked[1]-ranked[2]), delta_inf=float(np.max(np.abs(y-z))))


def compare_window(source_pairs, actual_pairs, read_experts):
    """Added/lost IDs of the forward's union; reject reads inconsistent with routing."""
    if len(source_pairs) != len(actual_pairs) or len(actual_pairs) not in (1, 3):
        raise ValueError('expected corresponding decode or prefill positions')
    old, new = ({e for row in rows for e in _pair(row)} for rows in (source_pairs, actual_pairs))
    if sorted(new) != sorted(read_experts):
        raise ValueError('observed expert reads differ from the actual route union')
    return sorted(new-old), sorted(old-new)
