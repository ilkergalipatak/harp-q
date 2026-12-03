"""Union actual CPU and device activity on one monotonic wall clock (nanoseconds)."""
from collections import defaultdict
import json
from time import monotonic_ns

CPU = {"read", "check", "sha", "crc", "common_sha"}
GPU = {"h2d", "other_copy", "expand", "compute", "memset"}
_READ_CALLS = {"read", "read_common", "read_coupled", "read_tail"}


class Probe:
    """Capture the actual preadv return count, not a planned extent size."""

    def __init__(self, row, sink):
        self.row, self.sink, self.events = row, sink, None

    def wrap(self, name, fn):
        def observed(*args, **kwargs):
            if self.events is None:
                return fn(*args, **kwargs)
            a = monotonic_ns()
            value = fn(*args, **kwargs)
            b = monotonic_ns()
            self.events.append((name, a, b, value if name in _READ_CALLS else 0))
            return value
        return observed

    def begin(self, j):
        assert self.events is None
        self.events = []

    def finish(self, j, start, stop):
        events, self.events = self.events, None
        self.sink.write(json.dumps([self.row,j,start,stop,events],separators=(",",":"))+"\n")


def _union(intervals):
    total = 0
    last = -1
    for a, b in sorted(intervals):
        total += max(0, b - max(last, a))
        last = max(last, b)
    return total


def without_device(host_intervals,device_intervals):
    """Wall time in the host intervals with no observed kernel/copy/memset active."""
    return _union([*host_intervals,*device_intervals])-_union(device_intervals)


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
