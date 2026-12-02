"""Matched batch-one timing boundary; deliberately optimistic Gen4 x16 link screen."""
from math import ceil, isfinite
import re
import numpy as np
from .anchor_residency import sizes


def clock(steps):
    positions = [0, *range(16, 64)]
    if len(steps) != len(positions) or any(
        (s, w) != (p, 1 if p else 16) or type(ns) is not int or ns <= 0
        for (s, w, ns), p in zip(steps, positions)
    ):
        raise ValueError('incomplete or misaligned 16+48 history clock')
    warm = np.array([ns / 1e6 for _, _, ns in steps[3:]])
    return dict(prefill_ms=steps[0][2]/1e6, count=len(warm), mean_ms=float(warm.mean()),
                p95_ms=float(np.percentile(warm, 95, method='linear')))


def link_screen(wire, parents, control_ms):
    if (type(wire) is not int or type(parents) is not int or not 0 < parents <= wire
            or not isfinite(control_ms) or control_ms <= 0):
        raise ValueError('invalid per-token transfer or time')
    # 16e9 raw transfers/s/lane x 16 lanes / 8 bits/B. No encoding/packet cost.
    bytes_per_ms = 32000000
    return dict(raw_link_floor_ms=wire/bytes_per_ms, parent_only_floor_ms=parents/bytes_per_ms,
                minimum_bytes_to_avoid=max(0, ceil(wire-control_ms*bytes_per_ms)))


def prefix_screen(step, index):
    """Hold GPU residency fixed; remove both adaptive tails and cap *existing* depths."""
    bases=step['base']
    if {r[0] for r in bases}!=set(index) or len(bases)!=len(index) or step['row']!=8192:
        raise ValueError('expected one embedding row and every baseline projection')
    h=[step['row']]*4
    for (name,depth,file_bytes,h2d),tier in zip(bases,step['sources'],strict=True):
        f,b=sizes(index[name],depth)
        if tier not in ('gpu','ram','disk') or (file_bytes,h2d)!=(f*(tier=='disk'),b*(tier!='gpu')):
            raise ValueError('baseline bill does not match the manifest and placement')
        for limit in range(1,5):
            if tier!='gpu': h[limit-1]+=sizes(index[name],min(limit,depth))[1]
    return h


def external_log(log, gib, layers):
    def one(pattern):
        found = re.findall(pattern, log, re.MULTILINE)
        if len(found) != 1:
            raise ValueError('missing or duplicate control witness: '+pattern)
        return found[0]
    scope, cap, swap = one(r'^scope (/sys/fs/cgroup/\S*/run-[^ /]+\.scope) (\d+) (\d+)$')
    peak = int(one(r'^peak (\d+)$'))
    if ((int(cap), int(swap)) != (gib<<30, 0) or not 0 < peak <= gib<<30
            or one(r'^oom (\d+)$') != '0' or one(r'^oom_kill (\d+)$') != '0'
            or int(one(r'offloaded (\d+)/33 layers to GPU')) != layers
            or 'found 1 CUDA devices:' not in log or 'NVIDIA GeForce RTX 4090' not in log):
        raise ValueError('incorrect external envelope, placement or OOM')
    buffers = {k:float(one(k+r' model buffer size\s*=\s*([.\d]+) MiB'))
               for k in ('CUDA0','CPU_Mapped')}
    if min(buffers.values()) <= 0:
        raise ValueError('expected CPU and GPU weight buffers')
    steps = [tuple(map(int, l.split()[1:])) for l in log.splitlines() if l.startswith('history_step ')]
    return dict(scope=scope, host_peak=peak, buffers_mib=buffers, clock=clock(steps))


def guest_reads(log):
    rows=[list(map(int,line.split()[1:])) for line in log.splitlines() if line.startswith('history_io ')]
    if [r[0] for r in rows]!=[0,*range(16,64)]:
        raise ValueError('missing guest I/O positions')
    deltas=[]; prev=0
    for _,before,after in rows:
        if not prev<=before<=after: raise ValueError('nonmonotone process read counter')
        prev=after; deltas.append(after-before)
    return deltas[0], deltas[1:]
