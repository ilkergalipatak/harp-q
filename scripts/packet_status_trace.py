"""Read-only study of four-byte validation copies in the frozen Mistral W6 traces."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def merged(events):
    result = []
    for start, end in sorted(events):
        if not 0 <= start < end:
            raise ValueError("invalid trace interval")
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    if not result:
        raise ValueError("empty trace intervals")
    return result


def intersection_ns(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        x, y = a[i]
        u, v = b[j]
        total += max(0, min(y, v) - max(x, u))
        if y <= v:
            i += 1
        if v <= y:
            j += 1
    return total


def coverage(gpu, host):
    gpu, host = merged(gpu), merged(host)
    limits = [(gpu[0][0], gpu[-1][1])]
    span = limits[0][1] - limits[0][0]
    busy = sum(v - u for u, v in gpu)
    inside = intersection_ns(limits, host)
    overlap = intersection_ns(gpu, host)
    return dict(span_ns=span, gpu_union_ns=busy, api_union_ns=sum(v-u for u,v in host),
                api_inside_ns=inside, api_with_gpu_ns=overlap, api_without_gpu_ns=inside-overlap,
                no_gpu_activity_ns=span-busy)


def status_copies(db, expected):
    # A left join exposes a missing API instead of silently dropping that copy.
    rows = db.execute("""
        SELECT m.correlationId,m.globalPid,m.start,m.end,r.globalTid,r.start,r.end,r.returnValue,s.value
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId)
        LEFT JOIN StringIds s ON s.id=r.nameId WHERE m.copyKind=2 AND m.bytes=4
    """)
    intervals, seen, threads, device_ns = [], set(), set(), 0
    for cid, pid, start, end, tid, lo, hi, rc, name in rows:
        if (cid in seen or tid is None or (tid >> 24) != (pid >> 24) or rc != 0
                or name != "cudaMemcpyAsync_v3020" or not 0 <= lo < hi or not 0 <= start < end):
            raise ValueError("unmatched or ambiguous four-byte CUDA copy")
        intervals.append((lo, hi))
        seen.add(cid)
        threads.add(tid)
        device_ns += end - start
    if len(seen) != expected or len(threads) != 1:
        raise ValueError("incomplete status copy stream")
    return intervals, device_ns


def audit(study):
    from check_packet_kernel import ORDER, device
    from harpq.integrity import sha256_file
    from packet_clock import PRIOR

    parent = study / "audit.json"
    if sha256_file(parent) != PRIOR:
        raise ValueError("wrong matched Mistral study")
    runs = []
    for i, (arm, record) in enumerate(zip(ORDER, json.loads(parent.read_bytes())["panels"]["device4"]["runs"], strict=True)):
        trace = study / f"device4-{i}" / "trace.sqlite"
        if (arm != record["arm"] or sha256_file(trace) != record["sqlite"]
                or device(trace, arm == "canonical") != record["value_ns"]):
            raise ValueError("wrong trace or dispatch")
        with closing(sqlite3.connect(trace.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            tables = ["CUPTI_ACTIVITY_KIND_" + t for t in ("KERNEL", "MEMCPY", "MEMSET")]
            contexts = set().union(*(db.execute("SELECT DISTINCT globalPid,deviceId,contextId FROM " + t) for t in tables))
            if len(contexts) != 1:
                raise ValueError("mixed device captures")
            gpu = db.execute(" UNION ALL ".join("SELECT start,end FROM " + t for t in tables))
            host, copy_ns = status_copies(db, 35328 + 224)
            runs.append(dict(arm=arm, trace=record["sqlite"], status_calls=len(host),
                             status_device_sum_ns=copy_ns, **coverage(gpu, host)))
    return dict(parent=PRIOR, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = audit(args.study)
    with args.output.open("x", encoding="utf-8") as stream:
        print(json.dumps(report, sort_keys=True, allow_nan=False), file=stream)
