# One immutable encoder block retained across translations

Registered before running the candidate. Compare against the **qualified
three selective RAM slots**, not the weaker zero-cache baseline:
[physical parent](evidence/marian-encoder-host.sha256). Same trained FP32
encoder, dynamic W4/W6 decoder, 256 source-only WMT segments in canonical
order from a cold start, batch 1, active KV on GPU. No new assets.

On first demand only, admit encoder block 1 to a private device allocation.
Blocks 0/2/4 still enter three pinned host slots on demand, 3/5 only pass
through pinned staging. Keep one temporary GPU block for the five other
layers; release it before target decoding. First source still reads and
uploads six frames. Each subsequent source should read two (3 and 5)
and upload five (all except 1). The retained device payload must be
distinct from the scratch slot and stay live during decode; charge its
actual allocation and report peak allocated and reserved. Warm GPU hits
reuse the same immutable device tensor, not a hidden reload or another
host checksum pass; authenticate every host-sourced frame before copying.

Use one fresh isolated WSL2 RTX 4090 GPU-0 worker, enforced 336 MiB
native PyTorch allocator, 4 GiB no-swap cgroup and unchanged thin core.
Require all 256 complete reference row hashes (including hidden,
full logits, token IDs, stops and ordered decoder packets), exactly
516 encoder reads and 1,281 uploads versus 771 / 1,536, same host arena
and decoder traffic, zero encoder accesses during decode. Both additional
capacity *used* and an allocator rejection are results: no increasing the
cap, changing precision or substituting a reduced panel. This is a
feasibility/traffic experiment, not a first-token speed measurement.

### Conditional lower-budget test

If and only if the 336 MiB full-score and traffic gate passes, run two
fresh **320 MiB** allocator workers: selective host slots only, then the
same host slots plus retained GPU block 1. This cap is 6 MiB above the
host-only parent's measured 314 MiB reservation but less than an extra
12.03 MiB block plus that reservation. The allocator can reorganize its
segments; arithmetic is not an admission decision. Same cold 256-source
panel, input order, isolation and reference. For completion require all
sources/score hashes and the identical per-arm traffic bill as at 336;
for a denial require a real model allocation OOM after successful cap
probes and reconcile every completed prefix against reference. No
fallback within a measurement or relaxing the cap. Report all four
combinations; recommend a cap-specific placement only if the pair
supports it. Do not infer latency from either limit.

## Result at 336 MiB: it fits, but does use additional VRAM

The RTX 4090 GPU-0 worker completed all 256 sources with the same
17,464 full FP32 score rows, generated IDs, 104,784 ordered decoder
selections and no accesses to encoder records during decoding. Mac
independently reconstructed the WSL result byte for byte. Same
WSL2/ext4 setup, driver 610.88, torch 2.7.1+cu126, no model startup
or latency claim. Counts include the cold first source (no warm-ups).

| Measured over 256 translations | Three selective RAM slots | Same RAM + block 1 retained on GPU |
|---|---:|---:|
| Encoder file reads / submitted device copies | 771 / 1,536 | 516 / 1,281 |
| Encoder file / H2D bytes | 9,723,531,264 / 19,368,247,296 | 6,507,577,344 / 16,152,815,616 |
| Peak GPU allocated / reserved (MiB) | 286.77 / 314 | 299.31 / 328 |
| Peak host cgroup (bytes) | 1,046,728,704 | 1,051,267,072 |

255 real device hits reused the same live 12,609,536-B backing after
the first demand. The scratch arena was distinct and released before
decode. Decoder file / H2D remained 1,719,705,600 / 2,129,723,392 B.
Actual source-side guest reads exactly matched requested file extents.
Including decoder packets after setup, file demand fell **28.10%** and
H2D **14.96%**. Peak allocated increased by **12.53 MiB**, reservation
by **14 MiB**; equal cap is not equal usage. This is losslessness against
the same quantized model, not quality parity with an unquantized model.

Reproduce with the [full-stream launcher](../scripts/run_marian_full_stream.sh)
and its sealed WMT source-only view. Use `--one-gpu` at 336 MiB,
`--lower-pair` for 320 MiB. Verify with
`scripts/audit_marian_one_gpu.py RUN WMT HOST_TIER PERIODS_SHA`;
add `--lower-parent UPPER_RUN` for the paired study. See
[portable artifact identities](evidence/marian-one-gpu.sha256).

## Result at 320 MiB: both fit; the GPU slot uses the full reservation limit

Both fresh workers admitted all 256 sources with zero model OOMs. Each
had one *intentional* cap-probe denial before setup, with successful
small allocations on either side. All 17,464 output score rows and
decoder choices still matched in each worker. Same traffic and peaks
allocated for a placement at either cap; the allocator did **not**
reserve the same number of bytes for the GPU-slot placement.

| Allocator limit | Placement | Sources | Encoder file / uploads (counts) | Peak allocated / reserved (MiB) |
|---:|---|---:|---:|---:|
| 320 MiB | RAM only | 256/256 | 771 / 1,536 | 286.77 / 314 |
| 320 MiB | RAM + GPU block 1 | 256/256 | 516 / 1,281 | 299.31 / 320 |
| 336 MiB | RAM only (sealed parent) | 256/256 | 771 / 1,536 | 286.77 / 314 |
| 336 MiB | RAM + GPU block 1 | 256/256 | 516 / 1,281 | 299.31 / 328 |

Lower-cap host cgroup peaks: 1,045,991,424 / 1,049,292,800 B, no swap.
Mac replayed both periods and the 336 MiB prerequisite, byte-identical
to the WSL report. The 1,335-test Linux gate passed with no skips; on Mac
1,335 Python tests ran with 32 explicit platform skips, and 15 CPU native
tests ran with 20 explicit platform skips. No native Ubuntu run.

For this measured panel, keep block 1 when minimizing weight traffic
at **either** tested cap. No crossover was observed at 320 MiB. A
328 MiB historical reservation would have falsely predicted failure at
320 MiB. The all-device and external baselines were not rerun here;
these results do not rank model quality or infer speed. A matched warm
TTFT/continuation comparison is needed before choosing a latency policy.

## Registered warm latency comparison at both limits

Clock only the two already qualified physical implementations. H is the
three selective host slots; G is H plus demand-retained GPU block 1.
Eight independent, nonoverlapping worker processes on the same RTX 4090:
320-H,G then 336-G,H in canonical source order; 336-H,G then 320-G,H in
reverse source order. Two canonical warm-ups per worker before its 256
measured segments. Exclude setup and warm-ups from time/byte estimates;
include them in verification. Use the existing monotonic host timestamp of
each greedy emission, no full-vocabulary readback inside the clock.

Primary gate: mean TTFT G/H ≤0.90 in **each** round at **both** caps,
upper bound of the paired two-sided 95% document bootstrap ratio <1
and pooled p95 no worse than H at each cap. Report p50 as well. Apply
the same 5,000 document resamples (seed 620429) to continuation ms/token
and total ms/source as descriptive endpoints. Do not claim a win if
either cap misses; do not infer file latency from a device hit that also
avoids host authentication. Receipts must match qualified token IDs,
stops, bands, uploaded payloads and direct extents; H/G warm encoder
reads must be 768/512 and uploads 1,536/1,280 per period. No other
changes to caps, prompts, decoder, hardware or locks. No new downloads.

### Warm clock result: first-token gate passed at both caps

All eight WSL2 GPU-0 processes finished in the registered order. Same
256 WMT24++ English→German sources / 170 documents, batch 1, two warm-ups
per period. At both caps every measured period reproduced the qualified
17,464 token IDs, stops and all selected decoder packets. Full-vocabulary
equivalence was independently qualified above; timed workers did not
copy logits to CPU for a second numerical test. Mac independently
reconstructed the exact WSL report from [raw period hashes](evidence/marian-device-clock.sha256).

| Cap/placement | TTFT mean / median / p95 (ms) | Mean continuation (ms/token) | Mean completed translation (ms/source) |
|---|---:|---:|---:|
| 320 MiB H | 57.81 / 57.16 / 62.11 | 5.991 | 460.51 |
| 320 MiB G | 49.22 / 48.82 / 52.05 | 5.903 | 446.01 |
| 336 MiB H | 57.49 / 57.14 / 60.42 | 5.891 | 453.49 |
| 336 MiB G | 49.10 / 48.81 / 51.44 | 5.889 | 444.93 |

Mean first-token time fell **14.86% / 14.60%** (320/336 MiB).
Forward/reverse ratios were 0.8528 / 0.8499 and 0.8536 / 0.8544.
Paired document-bootstrap 95% intervals for G/H: [0.8480, 0.8547] and
[0.8514, 0.8568]. Pooled p95 also fell at both caps. Mean full translation
fell **3.15% / 1.89%**. Continuation was 1.47% shorter at 320 MiB but
had no clear change at 336 MiB (ratio CI [0.9938, 1.0054]); do not claim
a decoder speedup across budgets. Model startup (1.93–2.12 s) is excluded.

Both rounds at both limits reproduced 768 → 512 encoder file requests
and 1,536 → 1,280 uploads across the warm panel. H/G file bytes including
the unchanged decoder were 11,405,402,112 / 8,176,836,608, matching guest
reads. H/G peak allocated 286.77 / 299.31 MiB, reserved 314 / 320 MiB
at the lower and 314 / 328 MiB at the higher limit. The candidate avoids
file I/O, host authentication and H2D for the retained block together;
these clocks do not isolate time spent in any one of them. This is a
matched **internal streamed-policy** improvement, not a win over an
external runtime, fully resident model or a second hardware platform.
Reproduce using `--device-clock`, then
`scripts/audit_marian_device_clock.py CLOCK WMT HOST UPPER LOWER PERIODS_SHA`.
