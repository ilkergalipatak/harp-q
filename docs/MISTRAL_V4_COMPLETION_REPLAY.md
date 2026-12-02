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

## Result: real overlap; keep the incumbent live path

WSL2 6.6.87.2/ext4 VHD, Threadripper PRO 9955WX, RTX 4090 GPU 0,
driver 610.88, PyTorch 2.7.1+cu126 for live execution; standalone
storage had CUDA masked. Existing binned 4 GiB/zero-swap experiment and
1,791 static frame seats. GCC 15.2, four validation workers, original
eight-thread host gate in live inference. Storage candidate vs stock:
mean −17.7% to −23.5%; p95 −16.1% to −26.6%. Versus the same task
dispatcher deliberately held at a barrier: mean −18.9% to −24.0%,
p95 −18.3% to −24.9%. In each ready replay 25,727–28,821 validation
tasks finished before the owner observed the final CQE batch of their
role. That is a caller observation, not the physical SSD completion time.

| Whole model, C row/order (mean / p95 ms) | Stock | Ready | Mean / p95 reduction |
|---|---:|---:|---:|
| 16 A | 350.88 / 395.46 | 338.79 / 404.63 | +3.44% / **−2.32%** |
| 16 B | 356.32 / 401.34 | 331.35 / 381.43 | +7.01% / +4.96% |
| 48 A | 346.05 / 376.30 | 322.12 / 360.64 | +6.92% / +4.16% |
| 48 B | 341.47 / 376.20 | 328.05 / 357.49 | +3.93% / +4.97% |

Each full 64×32,000 score file matched its historical reference byte
for byte. Every route, range completion identity, validation count,
warm guest I/O (225.03 / 201.43 MB/token) and paid host/device transfer
matched. All eight runs had 1,594 MiB of reserved CUDA memory; maximum
observed host peak 3,944,505,344 B, no OOM. Only 96 unique timed target
positions across two previously measured texts. No new Q4 clocks.
The predefined whole-model criterion failed; do not round a 4.97% p95
reduction up to a pass. The opt-in live implementation is preserved in
Git at **52c9a02**, not left in the active model worker. Its initial fault
fixture overflowed by multiplying a NumPy int16 tag by its byte stride;
the checked integer conversion and original failure log are retained.

To reproduce the native build on the original host (then use
`run_v4_completion_wsl.sh ROOT D`; opt-in model launcher at the snapshot):

```sh
g++ -std=c++17 -shared -fPIC -O3 -Wall -Wextra -Werror -msse4.2 -fopenmp native/src/v4_completion_replay_linux.cpp native/src/v4_frame_auth.cpp -l:libcrypto.so.3 -o "$wd/ready.so"
```

Private archive SHA-256 `92e4dc2e2d2bb96b9c668ff6e30eac3f61f9ad27a7f0af407b5af2d32e143c24`.
The [ledger](evidence/mistral-v4-completion.sha256) binds the native binary,
both fault qualifications, archived scores, service and live receipts.
Mac independently regenerated both WSL JSON reports byte-for-byte using
`audit_v4_completion_replay.py` and `audit_v4_completion_live.py`.
