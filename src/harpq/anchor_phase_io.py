"""Parent snapshots at token delivery: process I/O, not physical media service."""
from itertools import pairwise


def dense_read_floor(payload, gpu_pool, ram_pool, direct):
    """One use of each required distinct packet per step, no backing cache or reuse outside pools."""
    if any(type(x)!=int or x<0 for x in (payload,gpu_pool,ram_pool,direct)):
        raise ValueError('invalid packet ledger')
    floor=max(0,payload-gpu_pool-ram_pool)
    if direct<floor:
        raise ValueError('ledger violates fixed-pool model')
    return dict(floor=floor,gap=direct-floor)


def grade_scope(limit, peak, events):
    if min(limit, peak) <= 0 or any(events[k] < 0 for k in ('max','oom','oom_kill')):
        raise ValueError('invalid memory counters')
    quiet = events['max'] == events['oom'] == events['oom_kill'] == 0
    return dict(peak_excess=max(0, peak-limit),peak_ok=peak<=limit,no_pressure=quiet,
                strict_ok=peak<=limit and quiet)


def phase_io(rows, horizon, limit):
    labels = ['before-cold', 'before-launch', *(f'event-{i}' for i in range(horizon+1)), 'exit']
    if horizon < 2 or limit < 0 or [r['label'] for r in rows] != labels:
        raise ValueError('missing or reordered phase samples')
    if any(a['at'] >= b['at'] or a['events']['max'] > b['events']['max'] for a,b in pairwise(rows)):
        raise ValueError('non-monotonic clock or cgroup events')
    samples = [r.get('model_read_bytes') for r in rows[2:-1]]
    if any(type(x) != int or x < 0 for x in samples) or any(a > b for a,b in pairwise(samples)):
        raise ValueError('unavailable or reset model process I/O counter')
    prefill, *warm = [b-a for a,b in pairwise(samples)]
    return dict(ready_bytes=samples[0], prefill_bytes=prefill, warm_bytes=warm,
                over_limit_steps=[i for i,v in enumerate(warm,1) if v > limit],
                max_before_launch=rows[1]['events']['max'], max_ready=rows[2]['events']['max'],
                max_first=rows[3]['events']['max'], max_last=rows[-2]['events']['max'],
                majfault_ready=rows[2]['stat']['pgmajfault'], majfault_last=rows[-2]['stat']['pgmajfault'],
                file_last=rows[-2]['stat']['file'])
