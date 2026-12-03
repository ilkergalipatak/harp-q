"""Token-local, paid-first residual execution and independent extent accounting."""
import numpy as np


def serve_layer(layer, groups, low, energy, commit, refine):
    """One token. Keep only this layer's parent tickets until its choices are final."""
    start = layer * groups
    pairs = [low(k) for k in range(start, start+groups)]
    out = [x for _, x in pairs]
    paid = np.asarray([[energy(x) for x in out]], dtype="f8")
    picks = np.asarray(commit(layer, paid))
    if picks.dtype != bool or picks.shape != (1, groups):
        raise ValueError("expected one committed group mask")
    for j in np.flatnonzero(picks[0]):
        out[j] = refine(start+int(j), pairs[j][0])
    return picks[0].copy(), out


def verify_reads(mask, trace, index, index_bytes, quotas):
    """Reconstruct exact order, offsets and lengths from a separate sealed index."""
    m = np.asarray(mask)
    if (m.dtype != bool or m.ndim != 2 or min(m.shape) < 1 or len(quotas) != 2
            or any(m[p::2].sum() != q for p,q in enumerate(quotas))):
        raise ValueError("invalid token mask or quota")
    events = [(-1,-1,0,index_bytes)]
    counts = [0,0,0]
    marginal = 0
    def append(k, s):
        off, n, _ = index[k,s]
        events.append((k,s,off,n))
        counts[s] += 1
        return n
    for i, picks in enumerate(m):
        start = i * m.shape[1]
        for k in range(start,start+m.shape[1]):
            append(k,0)
            if i % 2 == 0:
                append(k,1)
        for j in np.flatnonzero(picks):
            marginal += append(start+int(j), 1 if i%2 else 2)
    if [tuple(x) for x in trace] != events:
        raise ValueError("file access inconsistent with committed mask")
    total = sum(r[-1] for r in events)
    return dict(total=total, mandatory=total-index_bytes-marginal, marginal=marginal,
                index=index_bytes, stage_reads=counts)
