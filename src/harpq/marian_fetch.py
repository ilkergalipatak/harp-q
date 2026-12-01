"""Diagnostic hooks only; the original read and both frame checks still execute."""
from time import perf_counter_ns

from .marian_band_cache import FRAME_PAIR, BANDS, FILE, GPU, LAYERS

REGIONS = ('preadv', 'validate_unframe', 'other_fetch')


def monitor(reader, clock=perf_counter_ns):
    """Install after W4 admission, before the enclosing fetch timer."""
    records = []
    events = []
    read, body, fetch = reader.direct_read, reader.body, reader.fetch

    def timed_read(fd, buf, offset):
        start = clock()
        n = read(fd, buf, offset)
        end = clock()
        events.extend((offset, n, start, end))
        return n

    def timed_body(blob, j, stage):
        start = clock()
        result = body(blob, j, stage)
        end = clock()
        events.extend((j, stage, start, end))
        return result

    def timed_fetch(band):
        events.clear()
        start = clock()
        result = fetch(band)
        end = clock()
        records.append([band, start, *events, end])
        return result

    reader.direct_read, reader.body, reader.fetch = timed_read, timed_body, timed_fetch
    return records


def split_cost(band, bounds, ns, record):
    """One complete file miss, contained in its own measured obtain-codes region."""
    if (len(record) != 15 or any(type(v) is not int for v in record)
            or type(ns) is not int or not 0 <= band < BANDS):
        raise ValueError('incomplete physical fetch')
    b, start, offset, n, r, s, j, stage, a, c, k, stage2, d, e, end = record
    lo, hi = bounds
    if (not lo <= start <= r < s <= a < c <= d < e <= end <= hi
            or not end-start <= ns <= hi-lo
            or (b, offset, n, j, k, stage, stage2) !=
               (band, band*FRAME_PAIR, FRAME_PAIR, 2*band, 2*band+1, 2, 2)):
        raise ValueError('wrong physical extent, frames, ordering, or fetch duration')
    syscall, checks = s-r, c-a+e-d
    return syscall, checks, ns-syscall-checks


def continuation_misses(tiers):
    """Source evidence is independent of the presence of diagnostic timers."""
    if not tiers or len(tiers)%LAYERS or any(t>GPU or t<FILE for t in tiers):
        raise ValueError('incomplete or missing trained band')
    return tiers[LAYERS:].count(FILE)


def _file_samples(tiers, bands, phases, by_layer):
    if not len(tiers)==len(bands)==LAYERS*len(phases) or len(by_layer)!=LAYERS:
        raise ValueError('incomplete sentence')
    used = [0]*LAYERS
    for pos, row in enumerate(phases):
        if len(row)!=LAYERS:
            raise ValueError('incomplete layer traversal')
        for layer, sample in enumerate(row):
            i = pos*LAYERS+layer
            if tiers[i]!=FILE:
                continue
            if used[layer]>=len(by_layer[layer]):
                raise ValueError('missing file receipt')
            delta = split_cost(bands[i], sample[2:4], sample[6], by_layer[layer][used[layer]])
            used[layer] += 1
            yield pos, sample, delta
    if used!=[len(r) for r in by_layer]:
        raise ValueError('unexpected file receipt on a cache hit')


def sentence_cost(tiers, bands, phases, by_layer):
    total = [0]*3
    missed = 0
    for pos, _, delta in _file_samples(tiers, bands, phases, by_layer):
        if pos:
            missed += 1
            total = [a+b for a,b in zip(total,delta)]
    return missed, total


def same_layer_room(tiers, bands, phases, by_layer):
    """Count measured misses and ns of preadv, independent base and their local minimum."""
    misses = read = base = room = 0
    for pos, sample, (pread, _, _) in _file_samples(tiers, bands, phases, by_layer):
        interval = sample[2] - sample[1]
        if interval <= 0:
            raise ValueError("invalid base interval")
        if pos:
            misses += 1
            read += pread
            base += interval
            room += min(pread, interval)
    return misses, read, base, room


def nominate(rows, ratios):
    if len(rows)!=2 or len(ratios)!=2 or any(len(row)!=3 or min(row)<0 or sum(row)<=0 for row in rows):
        raise ValueError('two complete phase totals required')
    winners = [REGIONS[row.index(max(row))] if row.count(max(row))==1 and 2*max(row)>=sum(row)
               else None for row in rows]
    if winners[0]==winners[1] and all(.75<=r<=1.25 for r in ratios):
        return winners[0]
    return None
