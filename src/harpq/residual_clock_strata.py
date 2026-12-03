"""Describe paired decode clocks, conditional on observed terminal-residual I/O."""
import math
from statistics import mean, median


def attribute(records, histories):
    groups = {'tail_read': [], 'no_tail_read': []}
    expected = {(row, j) for row in histories for j in range(1, 9)}
    used = set()
    for row, j, a, b, calls, nbytes in records:
        key = row, j
        if key not in expected or key in used:
            raise ValueError('missing or duplicate decode identity')
        if not all(math.isfinite(x) and x > 0 for x in (a, b)):
            raise ValueError('invalid paired clock')
        if (type(calls) is not int or type(nbytes) is not int or calls < 0
                or nbytes % 4096 or nbytes < 4096*calls or bool(calls) != bool(nbytes)):
            raise ValueError('invalid direct read accounting')
        used.add(key)
        groups['tail_read' if calls else 'no_tail_read'].append((a, b, nbytes))
    if used != expected or not all(groups.values()):
        raise ValueError('incomplete panel or absent stratum')
    out = {}
    for k, rows in groups.items():
        d = [a-b for a, b, _ in rows]
        out[k] = dict(n=len(rows), wins=sum(x < 0 for x in d), mean_delta_ms=mean(d),
                      median_candidate_ms=median(a for a, _, _ in rows),
                      median_reference_ms=median(b for _, b, _ in rows),
                      per_request_delta_ms=math.fsum(d)/len(histories),
                      guest_tail_B=sum(n for _, _, n in rows))
    out['decode_delta_per_request_ms'] = math.fsum(v['per_request_delta_ms'] for v in out.values())
    return out
