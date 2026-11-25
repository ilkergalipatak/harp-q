"""Offline read replay only: combine gapless packets without crossing admission boundaries."""
from dataclasses import dataclass, replace
from statistics import median
from typing import Iterable, Iterator


@dataclass(frozen=True, slots=True)
class Packet:
    matrix: str
    stage: int
    chunk: int
    pack: str
    offset: int
    size: int


def checked_projection(events: Iterator[Packet], row: list) -> list[Packet]:
    matrix, prefix, requests, size, _, gpu, ram = row
    misses = requests - gpu - ram
    if min(misses, gpu, ram, size) < 0:
        raise ValueError('invalid native ledger')
    result = []
    for _ in range(misses):
        p = next(events, None)
        if (p is None or p.matrix != matrix or not 0 <= p.stage < prefix or
                (result and (p.stage, p.chunk) <= (result[-1].stage, result[-1].chunk))):
            raise ValueError('direct read trace disagrees with projection or ordering')
        result.append(p)
    if sum(p.size for p in result) != size:
        raise ValueError('direct read bytes disagree with projection')
    return result


def spans(packets: Iterable[Packet], cap: int, max_packets: int) -> Iterator[Packet]:
    """Call separately per forward. A returned span retains its first chunk's identity."""
    if cap <= 0 or cap % 4096 or max_packets < 1:
        raise ValueError('invalid extent limits')
    run = None
    count = 0
    for p in packets:
        if p.size <= 0 or p.size > cap or p.size % 4096 or p.offset < 0 or p.offset % 4096:
            raise ValueError('invalid packet geometry or extent cap')
        if (run is not None and run.matrix == p.matrix and run.pack == p.pack and run.stage == p.stage
                and p.chunk == run.chunk + count and p.offset == run.offset + run.size
                and count < max_packets and run.size + p.size <= cap):
            run = replace(run, size=run.size + p.size)
            count += 1
        else:
            if run is not None:
                yield run
            run, count = p, 1
    if run is not None:
        yield run


def replay_time(job: dict, iolog: str, size: int, requests: int) -> int:
    opts, rd = job['job options'], job['read']
    expected = dict(ioengine='io_uring', direct='1', iodepth='1', replay_no_stall='1', read_iolog=iolog)
    if (job['error'] or any(opts.get(k) != v for k,v in expected.items())
            or job['iodepth_level']['1'] != 100 or rd['io_bytes'] != size or rd['total_ios'] != requests
            or rd['short_ios'] or rd['drop_ios'] or rd['clat_ns']['N'] != requests or rd['runtime'] <= 0
            or any(job[k][metric] for k in ('write','trim') for metric in ('io_bytes','total_ios'))):
        raise ValueError('fio did not complete the exact read-only QD1 replay')
    return rd['runtime']


FIO_ORDER = (1,4,4,1,1,4,4,1)


def paired_gate(times: list[int]) -> dict:
    if len(times) != len(FIO_ORDER) or min(times) <= 0:
        raise ValueError('expected eight successful ordered runs')
    changes = []
    for i in range(0, len(times), 2):
        a,b = times[i:i+2] if FIO_ORDER[i] == 1 else times[i:i+2][::-1]
        changes.append(100 * (a-b) / a)
    wins = sum(x > 0 for x in changes)
    return dict(pair_percent=changes, median_percent=median(changes), wins=wins,
                **{'pass': wins >= 3 and median(changes) >= 10})
