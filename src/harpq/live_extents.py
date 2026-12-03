"""Bounded, demand-driven reads. The next phase cannot be authorized in advance."""
from collections import defaultdict, deque


def phase_keys(arm, layer, groups, chosen=None, bundled=None):
    if arm not in ("split", "seekable") or groups < 1 or layer < 0:
        raise ValueError("unknown bank or layer")
    ks = range(layer*groups, (layer+1)*groups)
    if chosen is None:
        return [(k,s) for k in ks for s in ((0,1) if arm=="split" and not layer%2 else (0,))]
    if len(chosen)!=groups or (arm=="seekable" and (bundled is None or len(bundled)!=groups)):
        raise ValueError("wrong committed mask size")
    stage = 1 if arm=="seekable" or layer%2 else 2
    return [(k,stage) for j,k in enumerate(ks) if chosen[j] and (arm=="split" or not bundled[j])]


class PhaseReader:
    """Keep at most one current range per active file; return the original frame order."""
    def __init__(self, cap, fetch, merged):
        if cap < 4096 or cap%4096:
            raise ValueError("unaligned capacity")
        self.cap, self.fetch, self.merged = cap, fetch, merged
        self.order = None

    def begin(self, index, keys):
        if self.order is not None or len(set(keys))!=len(keys):
            raise ValueError("unfinished or duplicated phase")
        self.by_file, self.ready = defaultdict(deque), {}
        for k,s in keys:
            off,n,_ = index[k,s]
            if off<0 or off%4096 or n%4096 or not 0<n<=self.cap:
                raise ValueError("invalid indexed extent")
            self.by_file[s].append((k,off,n))
        self.order = deque(keys)

    def take(self, k, s, off, n):
        if not self.order or self.order[0]!=(k,s):
            raise ValueError("unpaid or out-of-order request")
        if (k,s) not in self.ready:
            pending = self.by_file[s]
            if not pending or pending[0]!=(k,off,n):
                raise ValueError("frame does not match authorized extent")
            members = [pending.popleft()]
            size = n
            while (self.merged and pending and pending[0][1]==off+size
                   and size+pending[0][2]<=self.cap):
                members.append(pending.popleft())
                size += members[-1][2]
            data = self.fetch(s,off,size)
            if len(data)!=size:
                raise OSError("short live range read")
            for group,start,length in members:
                self.ready[group,s] = (start,data[start-off:start-off+length])
        start, frame = self.ready.pop((k,s))
        if start!=off or len(frame)!=n:
            raise ValueError("range member does not match the live index")
        self.order.popleft()
        return frame

    def finish(self):
        if self.order is None or self.order or self.ready or any(self.by_file.values()):
            raise ValueError("phase did not consume all and only its paid frames")
        self.order = None
