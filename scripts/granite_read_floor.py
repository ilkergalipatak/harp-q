"""Guest ext4 O_DIRECT replay of a fixed, previously observed Granite trace; no model executes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import stat
import threading
from time import perf_counter_ns

import numpy as np

from budget_scope import cgroup, read_bytes, save
from harpq.granite_progressive import name_for
from harpq.granite_read_floor import reads_for
from harpq.granite_rtn_wire import frame_size
from harpq.integrity import sha256_file

MANIFEST = "6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f"
REFERENCE = "f221c3b31319dd45b100f64df872b88972c2281837177e31b18e2fd33ee916d1"
PERIODS = (1, 8, 8, 1)


def pinned(path, pin):
    if sha256_file(path) != pin:
        raise ValueError("unsealed " + str(path))
    return json.loads(path.read_text())


def schedule(pack, witness, matrices=None):
    unique, both = {}, []
    for req in witness:
        steps = []
        for t in range(7):
            groups = []
            for layer in range(24):
                for k, part in enumerate(("input", "output")):
                    rows = req["io"][layer][k][t]
                    experts = [r[0] for r in rows]
                    if len(experts) != 8 or experts != sorted(set(experts)):
                        raise ValueError("unexpected top-k")
                    group = []
                    for e, depth, tier, billed, _h2d in rows:
                        name = name_for(layer, e, part)
                        sizes = [8*frame_size(1024 if k == 0 else 512, s) for s in range(4)]
                        if matrices is not None and matrices[name]["size"] != sizes:
                            raise ValueError("bad manifest stage geometry")
                        job = []
                        for s in reads_for(sizes, (depth, tier, billed)):
                            path = pack / f"{name}.{s}"
                            job.append((path, sizes[s]))
                            if matrices is not None:
                                unique[path] = (sizes[s], matrices[name]["sha"][s])
                        if job:
                            group.append(job)
                    groups.append(group)
            steps.append(groups)
        both.append(steps)
    if len(both) != 2:
        raise ValueError("expected two request histories")
    return both, unique


def bill(groups):
    return tuple(map(sum, zip(*[(len(job), sum(n for _, n in job)) for g in groups for job in g])))


def run(a):
    cg = cgroup(6)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("disable GPU in storage-only worker")
    witness = pinned(a.reference, REFERENCE)["witness"]
    plans, files = schedule(a.pack, witness, pinned(a.manifest, MANIFEST)["matrices"])
    for path, (size, digest) in files.items():
        if path.is_symlink() or path.stat().st_size != size or sha256_file(path) != digest:
            raise ValueError("bad stage file: " + str(path))
    mtu = max(size for size, _ in files.values())
    qd = PERIODS[a.period]
    tls = threading.local()

    def read_job(job):
        if not hasattr(tls, "buf"):
            raw = np.empty(mtu + 4095, dtype=np.uint8)
            off = (-raw.ctypes.data) % 4096
            tls.buf = memoryview(raw)[off:off+mtu]
        for path, n in job:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECT)
            with os.fdopen(fd, "rb", buffering=0) as f:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size != n or f.readinto(tls.buf[:n]) != n:
                    raise ValueError("invalid or short direct read")
        return len(job)

    records = []
    with ThreadPoolExecutor(max_workers=qd) as pool:
        for rep in range(-1, 4):
            pair = [[], []]
            for q in ((1, 0) if rep % 2 else (0, 1)):
                for groups in plans[q]:
                    expected = bill(groups)
                    before = read_bytes()
                    tick = perf_counter_ns()
                    count = sum(sum((map if qd == 1 else pool.map)(read_job, g)) for g in groups)
                    ns = perf_counter_ns() - tick
                    moved = read_bytes() - before
                    if (count, moved) != expected:
                        raise ValueError(f"kernel/read count mismatch: {(count, moved)} != {expected}")
                    pair[q].append([ns, count, moved])
            records.append(pair)
    result = dict(period=a.period, qd=qd, trace=REFERENCE, manifest=MANIFEST,
                  source=sha256_file(Path(__file__)), unique=len(files), records=records,
                  host_cap=int((cg/"memory.max").read_text()))
    save(a.out, result)
    print(sha256_file(a.out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("period", type=int, choices=range(4))
    for key in ("reference", "manifest", "pack", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
