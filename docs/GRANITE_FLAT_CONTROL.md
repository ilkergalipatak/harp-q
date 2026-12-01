# Separate progressive loading from expert selection on Granite

Prospective mechanism control, not a new external recipe or language test.
The external Q8 comparison and the mixed W6/W8 quality decisions remain
closed. An engine can select only the routed experts **without** reading
progressive residual files. Compare three ways to deliver exactly the
same per-expert W6-midpoint or W8 weight to CUDA. No changes to HARP's
production pack, rank, precision, or sampling; no new downloads.

* **Progressive:** authenticated HQRG3201 base and necessary suffixes,
  stripped to compact bytes before upload, using the actual existing reader.
* **One flat bank:** contiguous interleaved sign/magnitude W8 codes and
  group32 FP16 scale words. Load W8 for every routed expert, mask the
  low two bits on the device if W6 was requested. This is not all-W8
  arithmetic. Keep the sign bit even on zeros.
* **Two flat banks:** store complete independent W6 and W8 projection
  images. W6 groups of four six-bit codes occupy exactly three bytes;
  no padding between groups. Read only the requested version. One
  authenticated, 4096-aligned extent per projection for both flat
  controls; SHA-256 and CRC32C for each version in a sealed sidecar.
  Report sidecar sizes separately; count both versions' storage even
  though only one is read. No untargeted expert payloads or warm slots.

Build flat weights only from the authenticated publisher expert tensors.
Before running the GPU, round-trip both widths for **every** scalar in
all 1,536 expert matrices versus the existing independent FP32 numerical
midpoint formula, comparing raw words including signed zero. Seal the
sidecar before loading any flat payload on the GPU. All source and
comparison artifacts stay outside Git.

Take the first scored request (index 2 after the two warm-ups) at its
first decode position (index 16) from **each** sealed native 64-position
roster; use the tight serial worker. Verify the original qualification,
route bytes and identities. Each position has 24 layers × eight selected
experts × two projections, W8 for the first two ranked experts, W6 for
the other six. Three separate offline GPU-0 workers receive the same two
route positions and only their own representation. No publisher weights,
oracle matrices, or model outputs mounted. Read by Linux O_DIRECT,
validate before GPU upload, hash reconstructed BF16 words on each call.
Require all 768 output hashes in each arm to match the progressive arm,
and reconcile actual requested files/bytes and copied device payloads
with the independent geometry. Report whole-bank storage and zero-retention
traffic separately. Invalid hashes, missing files or partial direct
reads invalidate the control; this is **not** fallback behavior for the
production progressive pack. No cold-cache filter flushing.

A claim of fewer cold-file bytes due to progressive coding alone requires
fewer expert file bytes than **both** non-progressive controls. A footprint
advantage requires comparison with both one-bank and duplicate-bank storage.
These are direction comparisons on fixed geometry, not sampled latency.
Do not call this a full model run, actual cache hit rate, NAND measurement,
latency improvement, or an external-engine win. For a serving claim,
qualification under real cache budgets and full-model clocks are still needed.

## Result: three-way storage/traffic trade-off

WSL2/ext4, RTX 4090 GPU 0, driver 610.88, PyTorch 2.7.1+cu126, one
selected position at a time, 4 GiB host with zero swap. All **1,207,959,552**
publisher expert scalars passed the independent W6/W8 FP32 round-trips;
the W8 bank masked to W6 also matched on every scalar. All 768 BF16
GPU projection digests matched in all three workers. The two arrays
of selected IDs were distinct. Each row below is the same geometry
on each position, not 768 independent performance samples.

| Selected-only representation | Expert files, whole model (MiB) | File read / position (MiB) | H2D / position (MiB) | Direct reads / position |
|---|---:|---:|---:|---:|
| Progressive HQRG3201 original stripe frames | 1,416 | 291 | 252 | 1,248 |
| Flat W8, truncate on device when needed | 1,224 | 306 | 306 | 384 |
| Two standalone flat W6/W8 banks | 2,160 | 252 | 252 | 384 |

Actual guest kernel read bytes equalled the submitted extent bytes in all
six arm/position cells. The 1,248 calls belong to this registered
per-projection/stage reader, **not** to the separate optimized native
[expert-paired reader](GRANITE_EXPERT_PAIR.md). The latter also retains
the same framed bytes on disk. Index sizes are separate: HQRG3201
560,833 B, shared control index 308,038 B. Totals are logical payload
file lengths, not filesystem metadata, physical blocks or NAND traffic.

Compared with flat W8, progressive reads 4.90% fewer file bytes and
uploads 17.65% fewer bytes, but occupies 15.69% more expert file space.
Compared with flat W6/W8, progressive saves 34.44% disk space but reads
15.48% more and uploads the same bytes. **Neither joint claim passed.**
Mac reproduced the exact WSL numeric report from the [sealed small
records](evidence/granite-flat-control.sha256). No new inference quality
or speed measurement; the external Q8 decision remains unchanged.

## Follow-up registration: compact four-stage paired files

The 39 MiB/position difference between progressive file and compact H2D
provides a concrete target without altering quantization. Derive a
separately versioned **experimental** image per expert; do not modify
HQRG3201 or the live native binary. Write the original authenticated
compact stage bodies, input then output per stage, across all stripes.
Here each component is naturally 4096-byte aligned. Move identity, exact
length, parent link, SHA-256 and CRC32C to a separately sealed sidecar.
Accept only a contiguous prefix: a file deliberately ending on a stage
boundary can execute that prefix; missing base, broken chain, interior
gap, wrong length, or corruption must fail. The base remains 2-bit; no
loss of the 2/4-bit options is permitted.

Build all 768 files from the certified original pack, not from language
examples. Reopen before sealing. On the same two previously fixed
positions, issue one direct read per selected expert for the exact W6/W8
prefix, expose only this representation to GPU 0, and compare all 768
BF16 projection digests to the prior worker. Require exact compact byte
counts and compare the expert bank *and sidecar* to the previous three
controls. Additionally qualify all four precision levels on boundary
experts (layer/expert 0/0 and 23/31) versus the old decoder, independent
of these positions. Only then consider adapting the budgeted native
reader. This is a pack/reader admission, not a latency gate.

### Result: compact expert pair passed the representation gate

The separately sealed `HQGC0001` release reopened all 768 expert-pair
files using O_DIRECT; all compact stage bodies matched the authenticated
original. No changes to quantization, expert rank or active KV. Two fresh
GPU-0 processes under the same 4 GiB/no-swap host scope then reconstructed
the selected weights. Both position panels matched all **768** old GPU
BF16 matrix hashes. All **16** additional projection checks also matched
(two boundary experts × two projections × four precision levels).
An actual truncated file returned depths 1/2/3/4 at the corresponding
boundaries; an absent or empty base, missing interior stage, last-byte
corruption and a partial stage were rejected. This is an experimental
export: it has not replaced the serving reader.

| Representation | Expert bank (MiB) | Expert bank + study index (bytes) | File / H2D per selected position (MiB) |
|---|---:|---:|---:|
| Original progressive | 1,416 | 1,485,344,449 | 291 / 252 |
| One flat W8 bank | 1,224 | 1,283,765,062 | 306 / 306 |
| Duplicate W6/W8 banks | 2,160 | 2,265,232,198 | 252 / 252 |
| **Compact progressive pair** | **1,224** | **1,284,208,993** | **252 / 252** |

Moving integrity metadata out of padded stripes eliminated **39 MiB per
position (13.40%)** vs the original, with unchanged H2D. Unlike either
flat strategy alone, the new layout combines the single bank's **weight
payload** size and the dual bank's **requested bytes**. Its 751,969-byte
index makes its combined file length 443,931 B larger than flat W8 with
the study's common control index (which also describes W6). On these
positions 192 successful paired O_DIRECT reads per position accounted
for all guest reads. Pairing the two flat projections could likewise
reduce their call counts; fewer calls alone are not a coding advantage.
Hashing, splitting the device buffer, and cold startup are not free;
we did **not** time them. This is not a quality win over Q8, nor a measured
speed or residency improvement on a full forward.

**Next gate:** adapt the *native paired* reader only. Before timing,
replay the full registered prompt/continuation cohorts at 224/288 and
384/320 MiB host/engine limits with the existing cache placement. Charge
the new index, working memory and verification at admission. Require
all full-vocabulary score words, ordered routes, per-step extents and
H2D data to match their appropriate references. On retained W6 a W8
request must consume only the linked final suffix, not reread the base.
No timing if the full capped worker fails.

WSL `flat-control-v1/compact-v1`, code `71e0cc3`, 1,351 WSL tests with
no skips. Mac reproduced both GPU runs' numeric report byte for byte from
the [compact evidence](evidence/granite-compact-pair.sha256); Mac CPU
checks do not supply NVIDIA timing. Reproduce with
`scripts/audit_granite_flat_control.py FLAT_DIR HQ_MANIFEST WORKERS_SHA`
and `scripts/audit_granite_compact_pair.py COMPACT_DIR --root FLAT_DIR
--workers COMPACT_WORKERS_SHA`.

## Full-model qualification protocol

Implementation `254b001`. The deployed `HQGI0001` catalog is a
208,936-byte fixed-width derivative of the enrolled compact release
index (24 layers × 32 experts × 4 stages); its SHA-256 is pinned in
both the native reader and supervisor. It ships instead of the JSON
release index inside the inference worker. The native reader opens a
selected expert in the WSL ext4 filesystem with `O_DIRECT`, authenticates
both projections' requested stage bodies, and passes exactly their
quantized bytes onward. A GPU- or RAM-retained W6 has a projection- and
expert-bound parent token. Upgrading it to W8 requires a single
393,216-byte tail at offset 1,277,952. Without a retained prefix, that
offset alone is not a valid weight.

Batch one on physical RTX 4090 GPU 0, driver 610.88, CUDA toolkit 12.9.86,
SM89, G++12. Each worker starts ten separate 16-ID prompts, feeds back
48 of its own greedy predictions, and resets its private cache between
requests. Only the prompts, slot map, trained shared weights, native
index, expert files and executable are visible to the isolated model
process; no continuation tape or reference scores. At all 64 positions
check 49,152 FP32 score words, the greedy decision, the consumed ID and
each layer's ordered eight experts against the independent quantized
reference. The existing two rosters have 18 distinct requests between
them, not 40 independent examples from four workers.

For traffic comparisons exclude the first two warmups and positions
0–15: 384 scored decode steps per arm. An independent chronological
cache simulation reconstructs which selected expert must come from
file, retained GPU or retained RAM and the required component lengths
for both projections. Verify the native receipt for every projection
and actual paired open/read counts, successful bytes and sum of offsets
at every token. These are **WSL guest file reads**, not NAND counters.
Tracked GPU memory excludes the CUDA context and other WDDM processes.

There is also a simple independent check on the byte difference. For
these trained shapes the old body already occupied whole 4 KiB units.
Its inline stripe header rounded each staged stripe up by another 4 KiB.
One pair contains eight stripes in each of two projections: moving
authentication metadata to the sealed catalog saves exactly 65,536 file
bytes per *fetched* stage pair. A disk miss uses three or four pairs; a
retained W6 upgrade uses one; a cache hit requiring no file saves zero.
This explains why the percentage does not equal an accuracy improvement
or an equivalent reduction in PCIe traffic.

### Result: same full-model outputs, 13.4% fewer expert file bytes

All four separate serial GPU workers passed: **640/640** full score rows,
consumed IDs and first argmaxes, **15,360/15,360** ordered layer routes
per worker. Each scored step's expert receipts agreed with the independent
tier/depth simulator. At fixed placement the number of successful paired
reads, expert H2D traffic, and tracked device peak were unchanged.

| Cohort / cap | File MiB/decode, framed → compact | H2D MiB/decode, both | Paired reads / 384 decode steps | W8 tail reads from a held GPU / RAM parent |
|---|---:|---:|---:|---:|
| Regression, 224/288 | 237.52 → 205.65 | 233.52 | 64,042 | 2,254 / 2,663 |
| Regression, 384/320 | 200.14 → 173.25 | 219.22 | 56,315 | 3,559 / 3,840 |
| Confirmation, 224/288 | 237.15 → 205.33 | 233.68 | 64,080 | 2,350 / 2,706 |
| Confirmation, 384/320 | 200.34 → 173.43 | 218.31 | 56,456 | 3,721 / 3,762 |

At both tight caps the host reached 224 MiB with zero OOM or swap, so do
not claim unused host headroom. Wide host peaks were 370.51 / 371.55 MiB;
tracked CUDA engine peaks tight/wide were 278.65 / 307.90 MiB. The GPU
still needs the same weight bytes: a host-resident prefix can avoid a
file read but still needs a host-to-device copy. These results qualify
the new storage representation at fixed quantized arithmetic, not a new
precision policy, an accuracy gain against BF16, or a speedup.

WSL study: `flat-control-v1/compact-v1/native-v1`. Preserve the original
four worker outputs. The first reporting pass serialized a transfer
counter in place of the period digest; the corrected report reconciles
each digest against the sealed worker roster. No worker was rerun or
selected. See the [native evidence ledger](evidence/granite-compact-native.sha256).
With the prior two context64 qualification directories available, replay
`scripts/audit_granite_compact_native.py STUDY CONTEXT32 WORKERS_SHA`.
For the small portable archive supply `--reuse-identical-local-outputs`:
only after checking the candidate's sealed raw score/route digests does
the offline auditor reuse byte-identical files from the earlier cohorts.
The live WSL audit reads the four candidate workers' actual raw files.
The Mac reproduced the corrected WSL report byte for byte (SHA-256
`c4b303fc…20dca5e5`). WSL ran all 1,356 Python tests without skips;
Mac `make check` passed with 32 Python and 20 native platform skips.
Keep the corrected `sealed-v2/result.json` and `portable-final/replay.tgz`
as the canonical release evidence, not the initial report.

## Next latency decision (fixed before any compact latency comparison)

The relevant baseline at this length is **certified framed pairs with one
selected-expert read ahead**, not the superseded serial path. See the
[64-position overlap experiment](GRANITE_FULL64_AHEAD.md). Do not compare
elapsed times from the non-counterbalanced serial qualifications above.

1. Require the compact serial full-model gate on both original cohorts and
   both caps. Then enable one read ahead on compact files: read only the
   next already-selected expert, authenticate its requested range before
   either projection is used, and preserve verified-parent fallback. No
   speculative expert, larger resident cache, alternate quantizer, quality
   policy, or new input. Repeat physical fault tests including a corrupt
   staged suffix and a staged whole-stage truncation.
2. Qualify compact-ahead on all four cohort/cap combinations before opening
   clocks. Compare scores/choices/routes/tier ownership to the same independent
   oracle, compact physical extents/H2D to compact serial, and completed
   staged reads per position to the chronological eligibility calculation.
   Retain zero host swap, the same memory caps, and no rise in tracked GPU
   peak. Fail closed on any mismatch; no timing or weaker baseline substitution.
3. If qualified, use the original regression timing roster, fresh processes
   in one boot and one physical GPU. F = framed-ahead; C = compact-ahead.
   Tight FCCF, wide CFFC, otherwise identical batch-one worker, verification
   enabled, cache cleared per request. Exclude two warmup requests, then
   time positions 16–63 in eight requests per period. Preserve all raw
   receipts; recheck every clock worker. Report paired mean/p95 host-step
   C/F ratios, both adjacent-order mean ratios, prompt wins, and a paired
   prompt-cluster bootstrap upper bound (5,000 draws, seed 620458).
   Pass only if at **each** cap mean and p95 ratios ≤0.95, both adjacent
   mean ratios <1 and ≥6/8 prompt means improve. A negative result retains
   the byte saving, not a latency claim. No TTFT, external-engine, total
   WDDM VRAM, NAND, or general model-quality claim follows from this test.

### Selected-read-ahead execution and replay

WSL `flat-control-v1/compact-v1/ahead-v1`, separate from `native-v1`.
The compact worker uses the existing persistent one-slot I/O thread; it
cannot submit a second expert while the slot is outstanding. It accepts
a completed range only for the requested layer, expert, starting depth
and desired depth. Compact bytes in the slot remain unusable until the
pair's stage CRC32C and SHA-256 have been checked on the consuming thread.
The archived previously qualified framed-ahead executable is the control
at each cap; do not rebuild a slower control or time serial in its place.
Both paths verify what they consume, but their authentication granularity
and host layout work differ. Even a passing clock measures the overall
reader change; it cannot attribute the whole difference to disk bytes.

The new corruption test failed with the prior reader and passed on an
owned copy of a real trained WSL file after the change (wrong expert,
altered staged tail, truncated whole stage, held W6 fallback). Neither
this probe nor the 1,358-test WSL run is a timing result.

With the earlier sealed context and compact serial directories present:

```sh
python scripts/granite_compact_overlap.py AHEAD_DIR CONTEXT32 SERIAL_DIR --run
# Require the externally recorded acceptance ledger; independently re-read
# all four outputs before starting the eight new timed workers.
python scripts/granite_compact_overlap.py AHEAD_DIR CONTEXT32 SERIAL_DIR --run --clock --qualification-sha QUAL_SHA
# With raw artifacts, no GPU needed:
python scripts/granite_compact_overlap.py AHEAD_DIR CONTEXT32 SERIAL_DIR --clock --qualification-sha QUAL_SHA --clock-sha CLOCK_SHA
```

Portable replay may add `--portable` to the last command: per-worker raw
scores, routes and projection traces can be supplied by hard link from
the *same representation* only if their digests match those recorded by
the new worker. Its own native log, physical range/staging counters, clock
samples, idle/scope and period receipts must still be provided.
Create this allowlisted archive with
`scripts/export_granite_overlap_evidence.py AHEAD_DIR NEW_ARCHIVE QUAL_RESULT_SHA`
(add `--clock-result-sha CLOCK_RESULT_SHA` for the completed clock).

### Four compact-ahead qualifications passed

Code `fc59ee4`, portable replay `7c14397`. On GPU 0 all four arms
matched the independent quantized reference on 640/640 full-vocabulary
rows, consumed IDs and greedy choices, and 15,360/15,360 ordered layer
routes **per arm**. The raw scores/routes and complete per-projection
I/O traces matched the compact serial worker for each arm. At every
position the issued and consumed counts both matched the independently
eligible selected reads; no unmatched request was credited as overlap.

| Cohort | Host / engine cap MiB | Staged and consumed / expert reads (384 decode steps) |
|---|---:|---:|
| Regression | 224 / 288 | 55,988 / 64,042 |
| Regression | 384 / 320 | 49,142 / 56,315 |
| Confirmation | 224 / 288 | 55,957 / 64,080 |
| Confirmation | 384 / 320 | 49,261 / 56,456 |

Tracked device peaks remained 278.65 and 307.90 MiB respectively;
zero swap or OOM in any scope. Both tight workers reached their host
cap. Eligible reads are about 87% of decode file operations; this is
**not** the fraction of I/O time hidden by computation. Final WSL suite:
1,359 tests without skips. The Mac independently reproduced the full
qualification JSON byte-for-byte from the [sealed evidence](evidence/granite-compact-ahead.sha256).
Only the eight separate registered periods can determine latency.

Before opening any elapsed-time comparison, additionally specify a
descriptive sensitivity check: drop each one of the eight scored
prompts together with all its positions and repeats; report the min
and max of the remaining pooled mean ratios. This does not add a pass
criterion, relax one or turn these prompts into an independent cohort.
Recalculate the primary ratios, prompt wins, order pairs and cluster
upper bound from the sealed raw clocks using integer step sums and a
separate Type-7 quantile implementation (`granite_clock_independent.py`).

### Result: compact-ahead saves file bytes but loses the latency clock

All eight fresh prompt-only processes in one WSL boot finished and
passed the score/route/depth/physical-range checks. Same host/engine
limits, placement, GPU 0, ext4, batch one and workload as above.
Each worker scored 384 continuing steps; there are eight distinct
scored prompts, **not** 3,072 independent observations. Both arms use
selected-expert read-ahead. Times are steady-clock *within* the native
step, including the 49,152-score copy, greedy selection and evidence
writes, not client TTFT or throughput for another model.

| Host / engine MiB | Mean ms framed → compact | p95 ms framed → compact | Adjacent compact/framed means | Prompt wins | One-sided 95% upper mean ratio |
|---|---:|---:|---:|---:|---:|
| 224 / 288 | 190.69 → 209.24 (+9.73%) | 203.04 → 227.09 (+11.85%) | 1.0949, 1.0996 | 0/8 | 1.1010 |
| 384 / 320 | 174.32 → 189.41 (+8.66%) | 186.56 → 208.03 (+11.51%) | 1.0843, 1.0889 | 0/8 | 1.1027 |

All four tight workers reached 224 MiB host; engine peaks stayed 278.65
and 307.90 MiB at the two respective caps. The leave-one-prompt-out
mean ratio ranged from 1.0953–1.0978 tight and 1.0783–1.0884 wide.
Neither primary gate passed. Keep the certified framed reader as the
faster **tested** option and the compact reader as an opt-in storage
trade-off. Do not attribute the slowdown to SHA, packing, memory
reclaim, or the drive in isolation: this clock did not separate them.
No equal-quality external-engine speed claim or scored W2/W4 workload.

The full WSL report reproduced byte-for-byte on Mac from the
[clock ledger](evidence/granite-compact-ahead.sha256). A second calculation
from all eight sealed raw logs separately recovered the gate, both
means and p95s, order ratios, wins and prompt-cluster bounds. Reproduce
with `scripts/granite_clock_independent.py AHEAD_DIR CLOCK_RESULT_SHA`.
