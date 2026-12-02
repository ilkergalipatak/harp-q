"""Union actual CPU and device activity on one monotonic wall clock (nanoseconds)."""
from collections import defaultdict

CPU = {"read", "check", "sha", "crc", "common_sha"}
GPU = {"h2d", "other_copy", "expand", "compute", "memset"}


def _union(intervals):
    total = 0
    last = -1
    for a, b in sorted(intervals):
        total += max(0, b - max(last, a))
        last = max(last, b)
    return total


def partition(start, end, spans):
    if not 0 <= start < end:
        raise ValueError("empty wall window")
    groups = defaultdict(list)
    for kind, a, b in spans:
        if kind not in CPU | GPU or not start <= a < b <= end:
            raise ValueError("unknown kind or event outside synchronized window")
        groups[kind].append((a, b))
    host = [i for k in CPU for i in groups[k]]
    device = [i for k in GPU for i in groups[k]]
    cpu, gpu, either = _union(host), _union(device), _union(host + device)
    return dict(wall=end-start, cpu=cpu, gpu=gpu, overlap=cpu+gpu-either,
                unassigned=end-start-either, by_kind={k: _union(v) for k,v in groups.items()})
