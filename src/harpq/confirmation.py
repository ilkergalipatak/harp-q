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


def quality_row(prompt,w4,original,native,dense,original_on_w4,free,original_on_free):
    from .generation_quality import conditional_choices
    from .history_lookup import replay_lookup
    from .memory_envelope import replay_sequence
    nq=len(replay_sequence(prompt,w4));replay_sequence(prompt,original)
    for x,n in ((native,nq),(dense,nq),(original_on_w4,len(w4)),(free,len(original)),(original_on_free,len(original))):
        if x.dtype!=np.float32 or x.shape!=(n,32000) or not np.isfinite(x).all():
            raise ValueError('incomplete or nonfinite score matrix')
    if free.argmax(-1).tolist()!=original:
        raise ValueError('original on-policy stream has no matching incremental decisions')
    def opportunity(tokens):
        r=replay_lookup(prompt,tokens,limit=32)
        return dict(proposed=r['proposed'],accepted=r['accepted'],saved=r['serial_passes']-r['predicted_passes'],
                    serial=r['serial_passes'])
    return dict(first_free_difference=first_difference(w4,original),w4=opportunity(w4),original=opportunity(original),
                conditional=conditional_choices(native[15:],original_on_w4,w4),
                packed_positions=nq,packed_argmax=int((dense.argmax(-1)==native.argmax(-1)).sum()),
                packed_max_abs=float(np.abs(dense-native).max()),packed_close=bool(np.allclose(native,dense,rtol=.002,atol=.002)),
                original_positions=len(original),original_replay_argmax=int((original_on_free.argmax(-1)==original).sum()),
                original_replay_max_abs=float(np.abs(original_on_free-free).max()),
                original_replay_close=bool(np.allclose(original_on_free,free,atol=.002,rtol=.002)))
