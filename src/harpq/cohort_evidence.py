"""Timing boundary for the fixed two-request, four-output round-robin pilot."""
def lane_errors(actual,gold):
    import numpy as np
    if (actual.ndim!=3 or actual.shape!=gold.shape or actual.dtype!=np.float32 or gold.dtype!=np.float32
            or not np.isfinite(actual).all() or not np.isfinite(gold).all()
            or not np.allclose(actual,gold,atol=.002,rtol=.002)
            or not np.array_equal(actual.argmax(-1),gold.argmax(-1))):
        raise ValueError("independent dense numerical or argmax mismatch")
    return np.abs(actual-gold).max(axis=(1,2)).tolist()


def round_timings(events,launch):
    if len(events)!=8:raise ValueError("expected eight emissions")
    last=launch
    clocks=[[],[]]
    for i,(request,token,stamp) in enumerate(events):
        if request!=i%2 or not 0<=token<32000 or stamp<=last:raise ValueError("invalid round or timestamp")
        clocks[request].append(stamp)
        last=stamp
    warm=clocks[1][-1]-clocks[1][0]
    return dict(ttft_ns=[c[0]-launch for c in clocks],completion_ns=[c[-1]-launch for c in clocks],
                intertoken_ns=[[b-a for a,b in zip(c,c[1:])] for c in clocks],
                warm_ns=warm,warm_outputs_per_second=6e9/warm)
