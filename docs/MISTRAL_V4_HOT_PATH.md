# Attribute the Mistral V4 hot path before changing it

Registered against `c865035`. Same C row 0, 22 teacher-forced serial
positions, score positions 16–21, GPU 0, existing WSL ext4 banks, eight
CPU gate threads, 4 GiB no-swap cgroup, original A-fitted RAM dictionary.
Do not download weights or expose future routing. Is time spent waiting
for direct reads, authenticating/staging, copying, or computing? Do the
answers survive a fresh process without changing any purchased groups?

First collect disjoint host wall intervals and counts on the six positions.
Time optional preadv separately from the rest of its open/mmap/counter/copy
helper. Separate packet authentication and cache handling, host packing,
synchronous upload calls, parent handling and the packed CPU gate.
Separately bracket native attention and FFN dispatch on the same CUDA
stream; report these intervals as overlapping stream time, never add them
to the host budget. Other transformer/device operations remain unattributed.
Require the same 22×32,000 scores, routes, optional bytes, host/VRAM
envelopes, and per-token guest bytes as the archived uninstrumented run.
Repeat in a new scope; report timing disturbance vs uninstrumented controls.

If serial optional service is the largest avoidable cost, try collecting
only the current role's already-determined misses and reading those
extents concurrently, then applying the existing frame validation and
staging in the original order. Never group across a router decision or
read an unrequested sibling. Require ≥10% lower **uninstrumented** mean
and p95 in both forward and reverse comparisons, otherwise do not
recommend the new path.

Supplementary external gate registered before the new board/clock runs:
keep the pinned Q4_K_M and 22 serial inputs, use the earlier smaller
10/33 GPU placement (no other layer-count search). Compare to cached
queued V4 at the two host caps, twice in opposite orders. Sample the same
single physical GPU's *whole-board* memory every 250 ms from before
launch to process exit for both paths. Call this a no-larger-sampled-
footprint control only if every paired Q4 sampled peak is ≤ V4's. It is
not a hard equal-VRAM cap. Re-verify Q4 score equality across budgets and
that HARP has the original V4 logits and exact direct-read bill.

## Decision: retain the opt-in, role-local queue; external gate fails

Single Mistral-7B-v0.1 request, WSL2 Linux 6.6.87.2, ext4 VHD, Ryzen
Threadripper PRO 9955WX, RTX 4090 GPU 0, driver 610.88, CUDA 12.9.86
SM89 kernel, PyTorch 2.7.1+cu126. Same physical host and model banks as
the [original RAM cache](MISTRAL_V4_RESIDUAL_CACHE.md). Values below are
the mean / linear p95 of the same six positions, two distinct process
orders. They are not independent documents or robust tail estimates.

| Host cap / order | Serial optional reads (ms) | Live io_uring (ms) | Mean / p95 reduction |
|---|---:|---:|---:|
| 2 GiB A | 3,068 / 3,133 | 2,604 / 2,627 | 15.1% / 16.1% |
| 2 GiB B | 3,064 / 3,126 | 2,615 / 2,630 | 14.6% / 15.9% |
| 4 GiB A | 1,555 / 1,609 | 834 / 878 | 46.4% / 45.4% |
| 4 GiB B | 1,554 / 1,599 | 830 / 891 | 46.6% / 44.3% |

The router still decides up first, then down from the actual intermediate.
For each of the 64 roles, prepare only current misses in file-offset
order; use a session-owned read-only fd, one aligned reusable slab and a
depth-64 io_uring. The queue never crosses a role boundary. Validate the
full frame SHA, coordinates, prefix ancestry, body digest, CRC and
padding on first use before packing. Every issued and completed
offset/length digest was independently rebuilt for all 22 positions.
The six measured positions averaged 1,420.5 direct ranges in 64 submit
calls per token; the largest submitted batch was 53. Guest bytes and
H2D payload are unchanged: the speedup is not from skipping weights.
All measured logits were bit-identical to the serial oracle at the same
budget and the active KV stayed on GPU. The CUDA allocator stayed at
1,580 MiB; the largest queued host peaks were 1,954,525,184 B and
3,672,182,784 B. No OOM. A separate ext4 fault fixture exercised corrupt
children, missing/truncated files, retention of a good predecessor,
repair and a base-only cold fallback.

**Where time went.** At 4 GiB, profiled serial preadv took 323–330 ms
per token, and the rest of the serial direct helper 189–193 ms. In the
queued path submission + completion wait took ~53 ms and queue
preparation ~8 ms. The remaining largest named host intervals are
parent upload 216–217 ms, child upload 125–128 ms and verification/cache
handling 224–226 ms. These are caller-wall intervals, not pure PCIe or
SHA bandwidth. Native attention and FFN CUDA stream brackets total
~36 ms in the queued profile; they overlap host time, omit other CUDA
work and are not a hardware lower bound. Profiled queued means were
867–872 ms versus 830–834 ms without profiling. The larger end-to-end
gain cannot be attributed solely to removing preadv calls.

**Smaller-footprint comparison.** Independent board-sampled pairs
with the same input and host limits gave:

| Host cap | Queued V4 mean (ms), A / B | Q4_K_M 10-layer mean (ms), A / B | V4 / Q4 mean |
|---|---:|---:|---:|
| 2 GiB | 2,613 / 2,621 | 1,089 / 1,082 | 2.40–2.42× |
| 4 GiB | 829 / 824 | 68.07 / 67.83 | 12.15–12.19× |

Q4 sampled **1,786 MiB**, HARP-Q **2,064 MiB** in every pair. Every
monitor began idle; the same sealed GGUF, b6000 libraries, prompt, eight
CPU threads and zero-swap caps were used. This rules out “Q4 only wins
because it occupied more GPU memory” for this one prefix. It does not
establish an equal hard cap, change the prior C PPL result, or demonstrate
publication-level superiority. Do not replace primary 14-layer Q4 with
this slower control when reporting the full study.

## Reproduce and next step

The [77-file ledger](evidence/mistral-v4-hot-path.sha256) accompanies
private evidence archive `d1ac61e0d2eea1f6869fad22619b31a4be7c11d7a4e67f8cf555cfa499fb5bcc`.
On WSL, compile the queue with the existing GCC 15.2:

```sh
g++ -std=c++17 -Wall -Wextra -Werror -O2 -shared -fPIC native/src/mc1_band_uring_linux.cpp -o "$d/v4-role-ring.so"
```

Use fresh output paths. `run_live_v4_reuse_wsl.sh ROOT D GIB 1 LABEL`
accepts control/profile, serial/ring, or queue-profile labels with
`-a`/`-b`. The primary queue order was 4-ring, 4-serial, 2-serial,
2-ring then the reverse. Run `run_v4_board_wsl.sh ROOT D EXT` after the
clocks and `qualify_v4_role_ring.py LIB D` for the negative controls.
From either machine, on an extracted evidence archive (`e`) and the
previous V4 residual-cache evidence (`old`):

```sh
export PYTHONPATH=src:scripts
python scripts/audit_v4_hot_path.py "$e" "$old"
python scripts/audit_v4_board.py "$e" "$old"
```

Both clock/board reports reproduced byte-for-byte on Mac; all 77
archived hashes passed. Python suite: 1,699 tests on each machine
(36 explicit platform skips on Mac, 26 on WSL); Mac CPU-only CTest had
zero failures. No timing reported above came from the Mac.

Next serving experiment: overlap transfer of a **required** parent with
the current role's frame verification/staging. Preserve both read
receipts and every checksum; use explicit CUDA lifetime events and charge
any second staging buffer to the same memory limits. Measure against the
queued path, not the old serial baseline. See also the independent
[resident-only quality experiment](MISTRAL_CACHE_BONUS.md).
