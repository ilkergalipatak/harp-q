"""Host monotonic intervals for the unchanged, serial, cold projection path only."""
from time import perf_counter_ns


class ColdCopyTrace:
    def __init__(self, engine, clock=perf_counter_ns):
        self.engine = e = engine
        self.original = load, host, device = e.reader.load, e.host_plane, e.device_plane
        self.reads, self.uploads = [], []
        self.pending = None
        self.name = None
        self.stage = 0

        def traced_read(name, depth):
            self.name, self.stage = name, 0
            return load(name, depth, span=lambda *v: self.reads.append(list(v)))

        def traced_host(body):
            if self.pending is not None or self.name is None:
                raise ValueError("unexpected host preparation outside serial cold path")
            a = clock()
            result = host(body)
            b = clock()
            self.pending = (len(body), a, b)
            return result

        def traced_device(tensor, width):
            size, a, b = self.pending
            c = clock()
            result = device(tensor, width)
            d = clock()
            self.uploads.append([self.name, self.stage, size, width, a, b, c, d])
            self.stage += 1
            self.pending = None
            return result

        e.reader.load, e.host_plane, e.device_plane = traced_read, traced_host, traced_device

    def finish(self):
        if self.pending is not None:
            raise ValueError("unfinished cold upload")
        e = self.engine
        e.reader.load, e.host_plane, e.device_plane = self.original
        return dict(reads=self.reads, uploads=self.uploads)


def account(report, inventory, forward_ns):
    """Each cold projection reads all its frames, then uploads their exact bodies in order."""
    count = sum(len(stages) for _, stages in inventory)
    if set(report) != {"reads", "uploads"} or not count or any(len(v) != count for v in report.values()):
        raise ValueError("incomplete cold inventory")
    result = dict(frames=count, file=0, body=0, read=0, auth=0, host=0, device=0)
    off = prev = 0
    for name, stages in inventory:
        for i, (size, _, _) in enumerate(stages):
            key, stage, size_read, a, b, c = report["reads"][off+i]
            if (key, stage, size_read) != (name, i, size) or not (prev <= a < b <= c):
                raise ValueError("wrong read interval or frame")
            result["file"] += size
            result["read"] += b-a
            result["auth"] += c-b
            prev = c
        for i, (_, size, width) in enumerate(stages):
            key, stage, payload, w, a, b, c, d = report["uploads"][off+i]
            if (key, stage, payload, w) != (name, i, size, width) or not (prev <= a < b <= c < d):
                raise ValueError("wrong host or device interval, plane or stage")
            result["body"] += size
            result["host"] += b-a
            result["device"] += d-c
            prev = d
        off += len(stages)
    result["other"] = forward_ns - sum(result[k] for k in ("read", "auth", "host", "device"))
    if prev-report["reads"][0][3] > forward_ns or result["other"] < 0:
        raise ValueError("trace outside first forward")
    return result
