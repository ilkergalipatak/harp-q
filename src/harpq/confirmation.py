"""Fixed eight-pair confirmation. A failed request cannot improve the aggregate by disappearing."""
import numpy as np

from .history_lookup import PANEL_ROWS
from .memory_envelope import sustained_stop


def first_difference(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),
                None if len(a)==len(b) else min(len(a),len(b))+1)


def paired_scores(serial,verify,x,y):
    for tokens,arr in ((serial,x),(verify,y)):
        sustained_stop(tokens)
        if (arr.shape!=(15+len(tokens),32000) or arr.dtype!=np.float32 or not np.isfinite(arr).all()
                or arr[15:].argmax(-1).tolist()!=tokens):
            raise ValueError('invalid full scores or inconsistent greedy stream')
    mismatch=first_difference(serial,verify)
    # Scores deciding the first unequal ID still have the same causal inputs.
    positions=15+min(len(serial),len(verify),mismatch or len(serial))
    x=x[:positions];y=y[:positions]
    close=bool(np.allclose(y,x,atol=.002,rtol=.002));argmax=int(np.sum(x.argmax(-1)==y.argmax(-1)))
    return dict(first_difference=mismatch,comparable_positions=positions,allclose=close,
                matching_argmax=argmax,max_abs=float(np.max(np.abs(x-y))),
                equal=mismatch is None and close and argmax==positions)


def gate(rows):
    if set(rows)!={str(r) for r in PANEL_ROWS}:raise ValueError('one result per registered pair required')
    if any('failure' in v for v in rows.values()):
        return dict(passed=False,aggregate_gate=None,failed=[k for k,v in rows.items() if 'failure' in v])
    if any(type(v[k]) is not int or v[k]<=0 for v in rows.values() for k in ('serial_ns','verify_ns')):
        raise ValueError('invalid completion time')
    a=sum(v['serial_ns'] for v in rows.values());b=sum(v['verify_ns'] for v in rows.values())
    aggregate=100*b<=92*a
    worst=all(100*v['verify_ns']<=105*v['serial_ns'] for v in rows.values())
    same=all(v['equal'] is True for v in rows.values())
    return dict(serial_ns=a,verify_ns=b,reduction_pct=100*(a-b)/a,
                aggregate_gate=aggregate,worst_gate=worst,quality_gate=same,passed=aggregate and worst and same)
