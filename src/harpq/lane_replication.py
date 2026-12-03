"""Frozen timing-only development panel. Align requests by ID, not process order."""
from hashlib import sha256
import numpy as np

ROWS=tuple(range(40,48))


def panel_rows(block):
    if type(block)!=int or block not in range(4):
        raise ValueError("invalid replication block")
    return ROWS[2*block:2*block+2]


def check_inputs(ids):
    ids=np.asarray(ids)
    if ids.shape!=(64,64) or ids.dtype!=np.dtype("<i8") or ids.min()<0 or ids.max()>=32000:
        raise ValueError("invalid development token matrix")
    def pin(i):return sha256(ids[i,:25].tobytes()).hexdigest()
    prior={pin(i) for i in (*range(5),*range(16,21))}
    current={i:pin(i) for i in ROWS}
    if len(set(current.values()))!=8 or not prior.isdisjoint(current.values()):
        raise ValueError("timing panel overlaps an earlier prompt or itself")
    return current


def compare(candidate,reference,within):
    def vectors(rows):
        if set(rows)!=set(ROWS):raise ValueError("incomplete prompt pairing")
        requests=np.array([rows[i][0] for i in ROWS])
        steps=np.array([rows[i][1] for i in ROWS])
        if steps.shape!=(8,8) or any(not np.isfinite(x).all() or x.min()<=0 for x in (requests,steps)):
            raise ValueError("invalid request or decode clocks")
        return requests,steps
    a,d=vectors(candidate);b,e=vectors(reference)
    gain=float(100*(np.median(a)/np.median(b)-1))
    tail=float(100*(np.quantile(d,.95)/np.quantile(e,.95)-1))
    wins=int(np.sum(a<b))
    return {"request_pct":gain,"p95_pct":tail,"wins":wins,
            "pass":bool(within and gain < -5 and wins>=6 and tail<=0)}
