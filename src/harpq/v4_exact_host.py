"""Causal placement for exact W2 host dots. Never omit a mandatory weight."""


def host_ranges(groups, paid, count):
    """Choose unpaid groups minimizing the runs of W2 bodies remaining on GPU.

    Removing from either outside edge costs no extra GPU run. Each interior
    gap used costs one, whatever fraction we take, so fill the longest first.
    Within each class prefer the longer gap, then the lower physical address.
    """
    paid = tuple(paid)
    if (type(groups) is not int or groups <= 0 or not paid or
            any(type(k) is not int or not 0 <= k < groups for k in paid)
            or len(set(paid)) != len(paid) or type(count) is not int
            or not 0 <= count <= groups-len(paid)):
        raise ValueError('invalid purchased groups or host count')
    ids = [-1, *sorted(paid), groups]
    gaps = [(left >= 0 and right < groups, left+1, right-left-1)
            for left, right in zip(ids, ids[1:]) if right-left > 1]
    out = []
    for _, start, length in sorted(gaps, key=lambda z: (z[0], -z[2], z[1])):
        if not count:
            break
        take = min(count, length)
        out.append((groups-take if start+length == groups else start, take))
        count -= take
    return sorted(out)
