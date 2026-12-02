# Move mandatory parent H2D off the foreground of optional packet service?

Registered against the accepted io_uring path at `52c6889`, before
measuring. Same WSL2 physical GPU 0, 4/2 GiB zero-swap scopes, packet
placement, live KV, C row 0, 22 serial inputs and six steady-state
positions. No downloads or new text. Three treatments, forwards and
backwards at both budgets: (i) original blocking parent acquisition then
live rank, (ii) same blocking copy but rank before acquisition, (iii)
rank first then enqueue that role's mandatory parent copy on the current
CUDA stream and authenticate/pack the optional leaves on the CPU before
releasing the pinned parent source. Keeping rank first matters: copying
the top indices to the CPU otherwise synchronizes earlier stream work.
No second parent buffer, cross-layer prefetch or change to which experts
or bands are available. The destination's previous and next GPU users
are ordered on one stream. Fence the source on success and on a failed
optional fetch. No skipped checksums.

Require the original per-budget scores and all routes, guest bytes, H2D
bill, per-role SQE/CQE extents, no OOM and the existing allocator cap.
All 64 FFN parents per position must be fenced in the candidate. Extra
witness runs query the event before/after CPU packing; do not use witness
clocks as serving measurements. For adoption at a given host cap require
≥10% reduction in **both** mean and p95 vs the original queued path
in **both** orders. Report the reorder-only ablation separately. A win
at one cap is not a win at both. These pilot clocks alone are not an
external speed or language-quality win.

Independent follow-up registered before its clocks: the queued profile
spent 224–226 ms in optional frame verification/cache handling at 4 GiB.
Try four CPU workers hashing the *already returned* missing frames of one
role and pack directly from that private ring slab. Keep header identity,
both SHA-256 checks, CRC32C, padding and ancestry; on any invalid frame
fall back to the reference prefix decoder on the same receipt. Keep
cache admission all-or-nothing until validation finishes. No extra weight
pool. Test native one-worker vs four-worker on the same code at 4 GiB;
compare four workers to Python verification on the overlapped path at
both caps in two orders. Use the same 10% mean/p95 rule per cap. Run
corrupt-frame tests before timing. Do not credit native verification with
gains already attributable to asynchronous parent DMA.

## Decision: retain overlap at both caps, four-worker verification only at 4 GiB

Full Mistral-7B-v0.1, single request, serial teacher forcing on C row 0,
WSL2 Linux 6.6.87.2/ext4 VHD, Ryzen Threadripper PRO 9955WX, physical RTX
4090 GPU 0, driver 610.88, SM89 CUDA 12.9.86, torch 2.7.1+cu126.
Same A-fitted map and 1,791 demand-filled RAM slots as the
[queued baseline](MISTRAL_V4_HOT_PATH.md). The table gives mean / empirical
p95 in ms per token. A and B are independent processes in opposite
treatment order, **not** independent text. Only positions 16–21 timed.

| Host cap / order | Blocking queue | Rank first, blocking | Rank first, asynchronous |
|---|---:|---:|---:|
| 2 GiB A | 2610 / 2658 | 2581 / 2598 | 2341 / 2350 |
| 2 GiB B | 2598 / 2614 | 2588 / 2600 | 2325 / 2345 |
| 4 GiB A | 812 / 881 | 866 / 996 | 592 / 610 |
| 4 GiB B | 838 / 909 | 875 / 1011 | 586 / 608 |

Rank order alone did not pass. Versus the original, actual overlap
reduced mean/p95 by **10.3–10.5% / 10.3–11.6% at 2 GiB** and
**27.0–30.1% / 30.7–33.1% at 4 GiB**. In separate instrumented
processes all 384 mandatory copies per cap were incomplete when packing
began; 182 (2 GiB) and 369 (4 GiB) had completed when packing ended.
These are event states, not precise transfer-time measurements.

| Host cap / order | Python verify on async | Native 1 worker | Native 4 workers |
|---|---:|---:|---:|
| 2 GiB A | 2326 / 2370 | — | 2266 / 2276 |
| 2 GiB B | 2328 / 2339 | — | 2260 / 2269 |
| 4 GiB A | 606 / 623 | 725 / 746 | 368 / 412 |
| 4 GiB B | 604 / 645 | 473 / 518 | 339 / 351 |

Four-worker validation on the private read slab clears its separate
4 GiB gate (mean −39.3% to −44.0%, p95 −33.9% to −45.5%) but not
its 2 GiB gate (mean −2.6% to −2.9%). One worker varied substantially;
do not treat either run alone as a stable estimate. The optimized
release/pilot paths are opt-in; no default precision, placement, disk
format or model changed.

All 24 processes reproduced the original per-budget **22 × 32,000
logits bit-for-bit**, all 22 × 64 roles and completion digests. Guest
reads stayed at 1,969.31 / 216.82 MB per measured token (2 / 4 GiB);
H2D stayed at 2,142,066,176 / 1,468,829,696 B. CUDA allocator
reservation was 1,580 MiB throughout; the highest host peaks were
1,954,676,736 / 4,294,967,296 B, no swap or OOM. One process reached
the 4 GiB cap: do not claim host-memory headroom. No new weights.

The fixture initially failed before timing because unpurchased bands
lacked their catalog digests. The corrected complete catalog still
writes only the requested 72 frames. At each worker count, eleven
separately modified frames with re-bound outer SHA were rejected and
the good preceding stage survived. The initial failure log is retained.

## Reproduce

Implementation snapshot `3f33c51`. The
[53-file ledger](evidence/mistral-v4-parent-overlap.sha256) covers raw
scores, receipts, native binary, fixture logs and reports; private
archive SHA-256 `33eef14f8444b53b37ef092ebfd07c2b7e37eb62c6c95d190e78b23786fc8a21`.
The raw reports reproduced byte-for-byte on Mac (not Mac timings).
On this WSL host, use existing GCC 15.2, libcrypto.so.3 and SSE4.2:

```sh
g++ -std=c++17 -shared -fPIC -O3 -Wall -Wextra -Werror -msse4.2 -fopenmp native/src/v4_frame_auth.cpp -l:libcrypto.so.3 -o "$d/v4-frame-auth.so"
PYTHONPATH=src:scripts python scripts/qualify_v4_frame_auth.py "$d/v4-frame-auth.so" "$d/v4-role-ring.so" "$crc" "$d"
PYTHONPATH=src:scripts python scripts/audit_v4_dma.py "$e" "$historical_queued_evidence" --auth
```

For fresh scopes use `run_live_v4_reuse_wsl.sh ROOT D GIB 1 LABEL`.
DMA order: 4 overlap/ordered/blocking, 2 blocking/ordered/overlap,
then reverse; isolated probes last. Authentication: 4 four/one/Python,
2 Python/four, then reverse. See the [longer paired trial](MISTRAL_V4_LONG_HISTORY.md)
before extrapolating these six positions.
