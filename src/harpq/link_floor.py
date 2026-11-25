"""Optimistic transport-only limits; not achieved throughput or an inference simulator."""
_NS=10**9


def _ceil(a,b):
    return (a+b-1)//b


def link_budget(ssd,h2d,ssd_bps,h2d_bps,target_ns):
    """Allow both one-way links their raw line rates simultaneously, with zero compute cost."""
    if any(type(v) is not int for v in (ssd,h2d,ssd_bps,h2d_bps,target_ns)) or (
            min(ssd,h2d)<0 or min(ssd_bps,h2d_bps,target_ns)<=0):
        raise ValueError('expected integer bytes, positive bytes/s and ns')
    s=_ceil(ssd*_NS,ssd_bps);g=_ceil(h2d*_NS,h2d_bps);floor=max(s,g)
    return dict(ssd_bytes=ssd,h2d_bytes=h2d,ssd_ns=s,h2d_ns=g,floor_ns=floor,target_ns=target_ns,
                excluded=floor>target_ns,cut_ssd_bytes=max(0,ssd-target_ns*ssd_bps//_NS),
                cut_h2d_bytes=max(0,h2d-target_ns*h2d_bps//_NS),
                min_tokens_per_sweep=max(1,_ceil(floor,target_ns)))


def nonresident_codes(weights,prefix,gpu_bytes,ram_bytes):
    """One dense GPU pass consuming all fixed-width codes once; ignore scales and all other state."""
    if any(type(v) is not int for v in (weights,prefix,gpu_bytes,ram_bytes)) or (
            weights<=0 or weights%4 or not 1<=prefix<=4 or min(gpu_bytes,ram_bytes)<0):
        raise ValueError('expected whole aligned planes and nonnegative residency')
    codes=weights//4*prefix
    return max(0,codes-gpu_bytes-ram_bytes),max(0,codes-gpu_bytes)


def cold_sweeps(emitted,count,horizon):
    """Two prefill groups release token 1. A verified decode group pays for an entire pass."""
    if (type(count) is not int or type(horizon) is not int or not 1<=horizon<=count<=32
            or any(type(v) is not int or not 1<=v<=4 for v in emitted) or 1+sum(emitted)!=count):
        raise ValueError('inconsistent greedy groups or response horizon')
    ready=1
    for i,width in enumerate(emitted):
        if ready>=horizon:return 2+i
        ready+=width
    return 2+len(emitted)


def panel_floor(rows):
    if len(rows)!=6:raise ValueError('the six distinct registered requests are required')
    if any(r is None for r in rows):return None
    time=sum(r['floor_ns'] for r in rows);target=sum(r['target_ns'] for r in rows)
    return dict(floor_ns=time,target_ns=target,excluded=time>target,
                individual_exclusions=sum(r['floor_ns']>r['target_ns'] for r in rows))
