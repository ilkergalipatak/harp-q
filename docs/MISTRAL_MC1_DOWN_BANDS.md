# Down-projection leaf screen: optional last stage, fixed lower prefix

Freeze before opening mask energies or output errors. Independent of the
ongoing matched-history decode panel: do not use its losses to choose this
policy. Motivation: all 32 down projections are disk misses at both
registered host caps in the original slot table. The H2D reuse floor rules
out substantial savings by rearranging unchanged packets alone.

* Fixed MC1 down weights, 28 W6 and four W8, 4,096 outputs × 14,336
  inputs. For each matrix, retain its complete lower prefix; only its
  last 2-bit stage becomes addressable by 224 contiguous bands of 64
  input channels (65,536 payload bytes/band over all outputs). Read
  112 per token, on disk misses only. No stage is used without its
  ancestors. No permutations, fit, layer substitutions or quota search.
* Charge full original framed lower stages. Replace the final framed
  stage with selected raw band bodies plus an 8-KiB SHA directory and
  a 4-KiB identity/parent header, conservatively reread per matrix.
  Charge a 4-KiB GPU selection table per matrix and all selected payloads,
  other paths unchanged. Report **modeled** bytes at both caps against
  verified observed totals. Require ≥5% less total file **and** H2D at
  both budgets. This is a layout hypothesis, not an implemented reader.
* Use all 12 × 32 saved down inputs in each earlier GPU corpus capture
  (`qhost.TyC18z/capture`). They come from a predecessor, **not** from
  MC1's new trajectories. Choose the 112 largest sums of squared inputs
  per token and layer, tie by lower band ID. Static control uses the
  same quota ranked by total energy of the **opposite** source's 12
  inputs at that layer. Full and truncated controls use all/no last
  bands. The selector never sees weights, targets, or future inputs.
  Static is an offline cross-source comparator, not a deployment fit.
* With genuine authenticated MC1 stripes, let D = W(full) − W(prefix).
  Per token/layer accumulate squared Euclidean missing-output error
  `||D ((1-mask) ⊙ x)||²` using FP64 dot products. Sum squared errors
  before dividing within each source. A dynamic candidate qualifies
  for full-model development only if dynamic SSE ≤50% of truncate-all
  SSE **and** ≤90% of static SSE on each source, as well as the traffic
  gate. Record individual errors, mask digests and selected disk runs.
  Do not infer next-token loss, speed or cross-machine generalization.

### Operator result on Windows/WSL2

The registered screen passed. The WSL CPU evaluated all 1,024 real
weight stripes (32 matrices) from the already sealed MC1 pack, in a
1 GiB/no-swap scope, using single-thread FP64 NumPy with no CUDA
device visible. Catalog fingerprints are in the [receipt list](evidence/mistral-mc1-down-bands.sha256).

| Source (12 inputs × 32 layers) | SSE: omit final stage | SSE: fixed half | SSE: dynamic half | Dynamic / fixed | Mean contiguous data reads per matrix (modeled) |
|---|---:|---:|---:|---:|---:|
| WikiText | 122.3083 | 33.9965 | 17.1474 | 0.5044 | 56.67 |
| Shakespeare | 116.6297 | 25.2650 | 13.6758 | 0.5413 | 56.82 |

Frozen placement, whole-token bytes (**observed current → modeled
candidate**): at 2 GiB host, file 3,475,251,200 → 3,236,569,088
(−6.87%); at 4 GiB, 1,697,128,448 → 1,458,446,336 (−14.06%).
H2D at both: 3,803,717,632 → 3,568,967,680 (−6.17%). The measured
computation used ordinary framed weights, not these hypothetical I/O
totals. Splitting a matrix into ~57 extents may cost latency. This
comparison to full MC1 is not a BF16 error, language-quality or
throughput result. Mac independently regenerated masks from authenticated
captures and replayed the decision and both traffic tables byte-identically;
it did not recompute the WSL weight projections.

Under the existing WSL `quarters-v1/deployment32-v1/down-band-screen-v1`,
`screen_mc1_down_bands.py measure PACK CAPTURE CRC` produces the raw
record. Use `audit RAW SHA MID ANCHOR_MANIFEST GROUP_MANIFEST MC1_MANIFEST
HISTORY CAPTURE` to verify the portable report.

### Physical sidecar qualification and next full-model gate

Before a full-model change, take exactly layers 0 (W6) and 1 (W8).
For all 24 captures per layer, try both the dynamic and fixed masks
with WSL/ext4 `O_DIRECT`. Require the exact set of 112 bands and bytes,
no holes overread, and no skipped authorization of any lower source
stage. For position 0 of each source and each policy, reconstitute all
4,096 output rows: unselected columns must decode exactly as the lower
prefix, selected columns as full MC1. Require the computed projection
SSE to match its earlier raw receipt within 1e−9 relative/1e−16 absolute.
No bandwidth or timing claim; do not change or replace the original pack.

MBL1 is an opt-in experiment, not a format migration. The 4-KiB
header is externally pinned and binds the name, geometry, depth, all
source-stage SHA-256 identities (including the original final stage),
and the SHA-256 of the 8-KiB directory. Each directory entry is a
32-byte SHA-256 and 4-byte little-endian CRC32C of one band. Selected
data are 64-KiB aligned-length row-major packed original codes with
4-KiB aligned offsets. Missing sidecar means the already loaded lower
prefix; corrupted selected data are rejected. The probe verifies the
ordinary lower frames before combining them. No active KV IO or GPU
upload is part of this CPU storage qualification.

If qualified, use **only** the existing 64-window × 64-target
development panel for the next full-model test. The full-leaf control
must first reproduce the archived MC1 `micro` window NLLs and up
selections. On the same 64 windows change only the down final stage,
using each position's own activation and the frozen 112-band rule.
Gate: upper one-sided 95% paired mean ΔNLL (candidate − full MC1)
≤ ln(1.01); resample the 64 paired windows with replacement, PCG64
seed 620475, 10,000 draws, linear quantile. No fit, retry, external
scoring, or clock on failure. This is a development gate against
MC1, not evidence against deployment Q4. The independent 3,072-target
matched-history panel on GPU 0 uses the unchanged MC1 worker.

**Physical result:** on the Windows/WSL2 ext4 filesystem all 96 requests
matched exactly. Each read 12,288 bytes of identity/directory and 112 ×
65,536 bytes of data, total 7,352,320 bytes per matrix. The actual data
reads ranged from 52–66 for layer 0 and 47–65 for layer 1, plus one
metadata read. All eight 4,096-output hybrid-weight checks matched the
registered SSE. The two files and raw extent lists remain on WSL in
`down-band-screen-v1/files-v1`; `probe_mc1_band_file.py PACK CAPTURE CRC
SCREEN_DIR FRESH_OUTPUT` reproduces them. These are actual guest direct
reads for the **two tested leaf files only**, not whole-model I/O, H2D or
physical NAND counters. The next GPU quality-only oracle loads one projection
at a time; it does not benchmark this file format or claim to read only half
a stage across the 64-window batch.

The two sidecars are each 14,692,352 bytes on WSL. This probe keeps the
original frames, so it **adds** 29,384,704 bytes of stored files; it does
not demonstrate a smaller total model on disk. No sidecars or raw weights
were copied to the Mac. The portable screen archive contains only input
captures, hashes, masks and operator errors.

The development worker is staged in `down-band-screen-v1/dev-after-history-v1`.
`dispatch.log` and `supervisor.pid` distinguish a live waiter from a
completed numerical run. The WSL worker passed its four focused tests
before waiting. It requires a sealed prior 3,072-target job, then runs
the control and half-stage candidate serially on GPU 0 in separate
4-GiB/no-swap scopes. The second run requires an exact historical replay
of the first. Use `control/verified.json`, `half/verified.json` and the
final `receipts.sha256` to distinguish admissions from a real result.

### Registered compact-device qualification (not a clock)

Keep the same layer 0/W6 and layer 1/W8, all 24 saved activations
and both original policies: 96 single-token GEMVs. Also omit the sidecar
once per source/layer (four fallback GEMVs). Before any GPU result, seal
an independent striped FP64 hybrid-weight reference for all 100 outputs
on WSL CPU. In the runtime namespace expose **only the complete lower
prefix files**, the two MBL1 sidecars and pinned metadata/inputs. Original
final stage files must not be visible. Reject any mismatch in selected
band IDs, observed direct read extents, prefix sizes or H2D lengths.
Per selected call the GPU wire is exactly 4,096 bytes of slots + 112
bands; on an absent leaf it is zero bytes. All 4,096 GPU output elements
must agree with the FP64 reference at the inherited MC1 tolerance
(atol 3e−5, rtol 2e−5), in a 2-GiB/no-swap WSL scope. Dynamic choices
must originate from the **resident GPU activation**, not an oracle mask.
Keep routing D2H, fixtures and validation copies separate from weight H2D.
First check the shared packed word calculation on CPU at output rows
0,127,128,4095 on every case. Build offline without a GPU, then
only admit the GPU qualification after the previously registered
development quality gate passes. No relaxations, language scores, latency
timing or additional data in this qualification.

**Verified before the GPU gate.** The WSL offline build produced a
standalone SM89 shared library (CUDA 12.9 / G++ 12, no GPU mounted).
`mc1_band_word.hpp` is compiled into both the host check and the CUDA
kernel. Mac and WSL focused tests reconstructed every synthetic weight bit
at both refinement depths with no, partial and complete leaves. Mac:
1,430 Python tests, no failures, 34 explicit skips; native CTest no
failures, CUDA disabled. Neither compilation nor a host test is a CUDA
result.

On WSL the full-frame process sealed 100 independent × 4,096-output FP64
reference vectors. A separate network-isolated, 2-GiB/no-swap worker
could see the five required lower-stage files in total, never the two
original high-stage files or the reference vectors. It made 100 real
guest direct-read calls at the **projection** level (multiple file operations
per projection), 96 with 112 chosen bands and four with the optional file
absent. The four boundary rows per projection (400 FP64 dots) matched
to a maximum absolute error of 2.78e−16. Complete prefix plus selected
leaf requests totaled 4,500,357,120 bytes across these repeated fixtures;
zero GPU/H2D, peak cgroup memory 119,607,296 bytes. Only the future
GPU qualification compares all 409,600 values. All weights and both
reference arrays remain on WSL. Its conditional supervisor waits on
`dev-after-history-v1`, not on the sign of an interim score: see
`compact-device-v1/gpu-dispatch.log` and eventually either
`gpu/verified.json` or `gpu-not-admitted.txt`.

**Read-count tradeoff, not latency.** The current direct reader uses one
whole-file `readinto` per missing stage. Replacing the last-stage call
by one metadata read plus the selected contiguous extents adds
1,790–1,856 calls per 32-layer WikiText input (mean 1,813.42) and
1,787–1,844 on Shakespeare (mean 1,818.25), on the **archived 12 inputs
per source**. Count contiguous starts in each saved 224-bit dynamic
mask, then sum the 32 counts for each position. Aggregate modeled file
saving is 238,682,112 bytes/position, or only 125.6–130.4 KiB saved per
added user-space read; not drive IOPS. This motivates a separate exact
range-queue comparison, not reading through gaps. The pre-existing
native io_uring/O_DIRECT test returned explicit skip 77 on WSL's
`/tmp` tmpfs (no authoritative `STATX_DIOALIGN`); setting
`HARPQ_DIRECT_IO_TEST_DIR` to the project ext4 passed, exit 0. It
tests that backend on fixtures, **not** MBL1 through io_uring. The
physical MBL1 receipts above are still the serial preadv path.
Subsequently the [MBL1 queue qualification](MISTRAL_MBL1_QUEUE.md)
replayed the same two-layer requests on real WSL ext4: identical
bytes, 5,450 completions but 110 positive submissions at depth 64.
This is not a full-model, GPU loading or latency result.
The [co-ready prompt qualification](MISTRAL_MBL1_PREFILL.md) in turn
found only 0.11% less dynamic file data than **one full sidecar per
group** at width 12, despite 83.37% less than twelve isolated reads.
Never count that 83.37% as a gain over a proper grouped dense baseline.

## Completed development and GPU qualification

On WSL2 RTX 4090 GPU 0 the full-leaf control reproduced the archived
64 development-window losses and up selections. The 112/224 candidate
then used exactly 112 bands at each of 4,096 positions in each of the
32 down projections. Against **full MC1**, mean ΔNLL was +0.0055243
nat/token (+0.554% relative PPL); the registered one-sided upper was
+0.0074091 nat/token (+0.744%). This **passes the +1% development
margin with a cost**, not a quality improvement. It is a dense numerical
oracle on the WikiText training split. It did not measure physical
savings or beat an external quantizer. Mac recomputed the gate from
both arms' raw target-loss matrices and the pinned original control.

The admitted two-matrix CUDA worker then ran 96 selected-leaf cases
and four missing-leaf fallbacks. The 100 × 4,096 outputs matched the
independent FP64 references at the frozen mixed tolerance
(`atol=3e-5, rtol=2e-5`, max absolute error 0.00010850). Every
selection and read interval matched its receipt. Totals across these
operator calls: **4,500,357,120 file B**, **4,466,802,688 weight H2D B**
and **23,296 route D2H B**. Mac recomputed the GPU report byte-for-byte
from the raw output array, reference, requests and manifest; see
[fingerprints](evidence/mistral-mc1-down-bands.sha256).
There is no full-model physical timing here. The separate
[external MC1 decode gate](MISTRAL_MC1_DECODE_HISTORY.md) failed on both
sources and is not superseded by this experiment.
