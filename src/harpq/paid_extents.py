"""Offline no-overread quote for a sealed single-token physical trace, not a timer."""
from collections import defaultdict


def ranges(trace, arm, groups_per_layer, cap):
    if (arm not in ("split","seekable") or type(groups_per_layer) is not int or groups_per_layer < 1
            or type(cap) is not int or cap < 4096 or cap%4096 or not trace
            or tuple(trace[0][:3]) != (-1,-1,0)):
        raise ValueError("missing index or invalid layer/ring geometry")
    batches, files, keys = defaultdict(list), defaultdict(list), set()
    for i,(k,stage,offset,n) in enumerate(trace):
        if (any(type(v) is not int for v in (k,stage,offset,n))
                or offset<0 or not 0<n<=cap or offset%4096 or n%4096 or (k,stage) in keys):
            raise ValueError("duplicate, unaligned or oversize extent")
        keys.add((k,stage))
        layer = k//groups_per_layer
        if i and (k<0 or stage not in range(3 if arm=="split" and layer%2==0 else 2)):
            raise ValueError("wrong index or group stage")
        # A file is a single stage. Grouping by layer AND file therefore also
        # separates before-commit and after-commit work, and preserves dependencies.
        batches[layer,stage].append((k,stage,offset,n))
        files[stage].append((offset,n))
    for extents in files.values():
        ordered = sorted(extents)
        if any(o+n>p for (o,n),(p,_) in zip(ordered,ordered[1:])):
            raise ValueError("overlapping file extents")
    result=[]
    for (_,stage),extents in sorted(batches.items()):
        members=[]
        size=0
        for frame in sorted(extents,key=lambda r:r[2]):
            _,_,offset,n=frame
            if members and (offset!=members[0][2]+size or size+n>cap):
                result.append((stage,members[0][2],size,members))
                members=[]
                size=0
            members.append(frame)
            size+=n
        result.append((stage,members[0][2],size,members))
    return result


def quote(trace, arm, groups_per_layer, cap):
    plan=ranges(trace,arm,groups_per_layer,cap)
    return dict(before=len(trace),after=len(plan),bytes=sum(v[2] for v in plan),
                max_read=max(v[2] for v in plan))
