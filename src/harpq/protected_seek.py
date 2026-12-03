"""Physical bill for the seekable control: some base extents include the high endpoint."""
import numpy as np


def verify_seek_reads(mask, bundled, trace, index, index_bytes, quotas):
    m, b = np.asarray(mask), np.asarray(bundled)
    if (m.ndim != 2 or min(m.shape) < 1 or m.shape != b.shape or m.dtype != bool
            or b.dtype != bool or len(quotas) != 2
            or any(m[p::2].sum() != q for p,q in enumerate(quotas))):
        raise ValueError("invalid mask, bundle map or quota")
    wanted = [(-1,-1,0,index_bytes)]
    mandatory = marginal = 0
    for i, picks in enumerate(m):
        start = i*m.shape[1]
        for k in range(start,start+m.shape[1]):
            off, n, _ = index[k,0]
            wanted.append((k,0,off,n))
            mandatory += n
        for j in np.flatnonzero(picks & ~b[i]):
            k = start+int(j)
            off, n, _ = index[k,1]
            wanted.append((k,1,off,n))
            marginal += n
    if [tuple(row) for row in trace] != wanted:
        raise ValueError("unexpected seekable file read")
    return dict(total=mandatory+marginal+index_bytes, mandatory=mandatory, marginal=marginal,
                index=index_bytes, separate_upgrades=int((m & ~b).sum()),
                bundled_unselected=int((b & ~m).sum()))
