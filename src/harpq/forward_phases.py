"""Attribute paired request deltas with additive means, not a sum of medians."""
import numpy as np


def split(candidate,reference):
    def unpack(rows):
        if set(rows)!=set(range(40,48)):raise ValueError('unpaired panel')
        req=np.array([rows[i][0] for i in sorted(rows)])*1000
        d=np.array([rows[i][1] for i in sorted(rows)],dtype=float)
        if d.shape!=(8,8):raise ValueError('incomplete decode')
        pre=req-d.sum(1)
        if not all(np.isfinite(v).all() and v.min()>0 for v in (pre,d)):raise ValueError('invalid clocks')
        return req,pre,d
    a,p,d=unpack(candidate);b,q,e=unpack(reference);delta=d-e
    x=float(np.mean(a-b));y=float(np.mean(p-q));z=float(np.mean(delta.sum(1)))
    if abs(x-y-z)>1e-7:raise ValueError('unaligned phase residual')
    return dict(mean_request_delta_ms=x,mean_prefill_delta_ms=y,mean_decode_sum_delta_ms=z,
                decode_wins=int((delta<0).sum()),median_position_delta_ms=np.median(delta,axis=0).tolist(),
                prefill_median_ms=[float(np.median(p)),float(np.median(q))],
                per_row_request_delta_ms=(a-b).tolist())
