# Validate each already-demanded extent at completion?

Registered on the WSL2 host before clocks. Replay actual warm Mistral C
rows 16 and 48, positions 16–63. Reconstruct cold-to-warm cache misses
from the complete live ranks and A-fitted map; bind every expected offset
and full-length completion to the archived role digest. Only already
requested ranges within one up/down role in flight. One aligned slab
(72 frames), depth 64, four validation threads maximum, 4 GiB no swap,
read-only ext4 direct reads. Do not skip CRC, either SHA, geometry, zero
padding or parent binding. On an invalid frame drain reads and join work;
preserve bytes so the existing longest-valid-prefix decoder can recover.

Compare (S) old batch read + old four-thread validation, (B) same task
dispatcher as the candidate but release no work until all CQEs arrive,
(R) enqueue validation as each successful extent completes. Each process
warms up by replaying position 15; no clocks for preparing packet plans
or reference digests. Measure per-position sum of 64 native service calls,
not model/token latency. Row 16 S/B/R then R/B/S, row 48 reverse, fresh
scopes each time. Log raw per-role clocks, read receipts and number of
validation tasks started/finished before caller observes the last CQE.
Require at least 10% lower mean AND p95 vs BOTH controls per row/order,
nonzero witnessed early starts in every ready run, equal bytes/ranges and
successful corruption/ancestor fixtures before live integration. If it
fails, do not alter the serving path or assign a GPU speedup.

### Conditional live gate (registered after the storage pass, before GPU clocks)

All four paired storage comparisons passed. Integrate behind an explicit
research flag. The ring's attestation covers one role, the returned slab,
its exact frame indices and immutable catalog pins. Consume once; a failed
proof must still use the serial longest-valid-prefix decoder. Repeat the
fault fixtures at this boundary before timing. No change to model arithmetic,
cache admission/placement, OpenMP settings, pinned pools or GPU workspace.
In fresh WSL GPU 0 scopes, row 16 stock/ready, row 48 ready/stock, then
repeat both in reverse order. Use all 64 tokens, score positions 16–63.
Require every score file bit-identical to its historical original, equal
trace/range hashes and counts, warm guest bytes, parent & child transfers,
4 GiB no swap, original CUDA cap, and ≥5% lower uninstrumented mean AND
p95 in **all four** pairs. Report all comparisons (even a tail failure).
Never add a storage replay saving to measured model time.
