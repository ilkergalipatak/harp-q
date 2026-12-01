# Layer-at-a-time Marian source encoding

Unlike an autoregressive decoder, the six encoder blocks are needed only
once per source sentence. Test actual lossless FP32 movement first, not a
new quantizer, selector or faster translation claim. Existing WSL assets
only. Use every source in the 12 authored test pairs in original order,
no WMT or German target as input. Batch 1, no inter-sentence weight cache,
4 GiB host, zero swap, isolated GPU 0. Compare two fresh processes:
all original encoder layers resident vs one reusable GPU weight arena.
Keep token and positional embeddings resident in both. The candidate
receives no original checkpoint or resident encoder block file.

Build six 4096-aligned block records from the sealed FP32 core. Authenticate
each entire record (SHA-256 and CRC32C), read O_DIRECT to pinned RAM, and
send only its actual parameter bytes to one reusable GPU slot. No read or
update of decoder weights/KV. For **each** source require equality of all
FP32 hidden-state words after each of the six encoder blocks and the final
output versus the resident GPU implementation. Reconcile exactly six
ordered file reads and H2D payloads per sentence; reject leaked original
weights, OOM, or extra GPU parameter copies. Use the same token IDs and
model config, no tunable subsets. Advance to full translation only if
all checks pass and peak PyTorch allocated memory for this encoder-only
workload falls by at least 48 MiB. Report requested/guest file bytes,
H2D and both allocator peaks, not device-wide VRAM or decode latency.

**Outcome: encoder gate passed on the RTX 4090.** Same 12 sentences,
96 source tokens and 72 block outputs; every FP32 digest and all 12 final
outputs identical. The resident path used six blocks of 12,609,536 B.
The streamed path authenticated one 12,611,584-B aligned block per layer,
then copied just its payload to the same 12,609,536-B GPU arena. The
120,039,424 B of common embedding/position tensors remained resident.

| Encoder-only workload | Resident | Streamed |
|---|---:|---:|
| Peak PyTorch allocated | 231,048,704 B | 168,001,024 B |
| Peak PyTorch reserved | 245,366,784 B | 171,966,464 B |
| Per-source encoder block file reads after setup | 0 B | 75,669,504 B |
| Per-source encoder block H2D after setup | 0 B | 75,657,216 B |

Peak allocated fell **60.13 MiB (27.29%)**, exactly five block payloads.
Over all sources the stream submitted 907,886,592 B H2D and observed
908,034,048 guest process read bytes, equal to the requested aligned
file bytes. Resident guest process reads were 3,035,136 B despite zero
encoder-block loads inside the sentence interval. Setup, including
resident weight upload, is not part of those traffic counters. These
are not physical NAND bytes. Streams share no state between sources
except fixed buffers and resident embeddings. WSL2/ext4, GPU 0, driver
610.88, torch 2.7.1+cu126, eager attention, TF32 off, two CPU threads.
Both arms recorded intermediate outputs for correctness; not a speed
test. It does not show that a whole translator fits in 160 MiB, give
a translation score or establish an advantage for encoder quantization.

Reproduce on the admitted WSL host with a fresh output directory:

```sh
bash scripts/run_marian_encoder_stage.sh "$ROOT" "$SRC" "$MARIAN" "$OUT" "$CRC_LIB"
```

Offline preparation may read the complete sealed shared state; the
stream worker cannot see it or the original checkpoint. The wrapper
uses two network-isolated scopes and mounts only the exact fixture for
each arm. On another machine, replay without model weights using
`scripts/audit_marian_encoder_stage.py CORE OUT MANIFEST_SHA RESIDENT_SHA
STREAM_SHA` and the old source panel/seal in CORE. The original WSL and
Mac reports are byte-identical. [Study pins](evidence/marian-streamed-encoder.sha256).
Running that launcher from scratch in a second directory reproduced the
same fixture digest, all hidden states, and the exact 63,047,680-B peak
reduction. Its own Mac replay also matched WSL. The repeat used the same
GPU and same 12 sources, not new test sentences.

### Next gate: real translation, not another encoder-only test

Freeze the same 12 source-only inputs, batch one, no downloads. Compare
the **same** calibrated dynamic six-fc2 decoder and wide code cache,
with only resident vs ME1 source encoding changed. Retain any original
embedding/LM-head storage ties: do not manufacture a memory saving by
duplicating the control's vocabulary weights. On the stream path never
install all encoder layers on GPU; discard the encoder weight workspace
after the source pass, before decoding. Keep the encoder output and
active decoder KV on GPU throughout generation. Require equality of
every greedy score row, emitted ID/stop, ordered band and actual optional
read/H2D bill for each source. Require six ordered ME1 reads per source
and **zero** during target decode. Report GPU allocation peaks from
model setup through translation, phase-specific peaks, cgroup peaks
and traffic separately. Whole-model acceptance: exactness and ≥48 MiB
lower full-run peak allocated; do not inherit that saving from this
encoder-only result. No WMT, timing or external-quality claim from
these 12 inputs. Do not proceed to a broader panel on a failed gate.

### Full translation: 12 authored sources

The registered gate **passed**. The control and candidate generated all
102 target IDs across 12 sentences (all EOS). Every full 58,101-value
FP32 score row, encoder output, ordered band, verified range and H2D
receipt matched. There were 612 actual fused decoder refinements per arm.
Four views shared the same trained vocabulary storage before and after
the move to GPU. Active self/cross KV stayed on GPU for all six decoder
layers at every step. The candidate never had the full shared checkpoint
in its namespace; it released the one-block GPU arena before each decode.

| Bytes, whole-model process | Resident encoder | Streamed encoder |
|---|---:|---:|
| Peak PyTorch allocated, setup included | 359,331,840 | 295,720,448 |
| Peak allocated during source / target phases | 358,768,128 / 359,331,840 | 295,720,448 / 283,674,624 |
| Peak PyTorch reserved | 360,710,144 | 308,281,344 |
| Peak 4 GiB no-swap host cgroup | 982,495,232 | 973,172,736 |
| Encoder requested file / H2D, after setup, all sources | 0 / 0 | 908,034,048 / 907,886,592 |
| Decoder optional file / H2D, all sources | 16,547,840 / 15,564,800 | 16,547,840 / 15,564,800 |

Whole-run allocated saving **60.66 MiB (17.70%)**, not the encoder-only
percentage above. Six encoder reads per source, none during target decode.
Each score row was copied to CPU for verification, not timed; the GPU
encoder output and KV, not the CPU digests, fed the actual next step.
This preserves the *same quantized decoder*, not FP32 translation quality.
Same hardware/configuration as above, no warm-up or clocks. Reproduce with
`bash scripts/run_marian_full_stream.sh ROOT SRC SIX ME1_FIXTURE NEW_OUT CRC_SO UNPACK_SO`.
The independent Mac replay required only metadata and small receipts;
[evidence pins](evidence/marian-full-translate.sha256).

### Next registered test: length and workload generalization

Use the **entire existing 256-source WMT24++ en→de free view** (170 documents),
in its stored order, with exactly the same workers and no previous cache
state per sentence. This is independent of the 12 authored sources, not
new or blind data for the project. No target text, teacher forcing, new
weights, tuning, time endpoint or document dropping. Test all greedy rows
up to the existing EOS/cap; require exact score/ID/stop, encoder-output,
ordered selection and replayed byte bills for every source. Exactly six
authenticated ME1 loads per source, zero in decode. The same whole-panel
peak allocated saving of at least 48 MiB is required, regardless of
context length. Retain failures and cap hits. A pass establishes a memory
trade-off on this panel, not better translation, lower physical disk reads
or faster generation. WMT reference scoring and clocks are separate gates.

### Whole-model WMT result: less GPU memory in exchange for source reads

**Passed on the registered full panel.** Single RTX 4090 GPU 0 on
Windows/WSL2 ext4, same driver, CUDA and settings as the authored run.
All 256 sources (3–212 tokens; 17,580 in total), 17,464 actual generated
positions, including four EOS-cap stops. All encoder output hashes and all
full-vocabulary FP32 score rows, tokens, stops and 104,784 ordered decoder
band decisions matched across arms. Both held active self/cross KV on GPU.
The result also matched the *older, separately run* fused-wide control on
256/256 for IDs, stop flags, bands, residency source, range digest and
optional file/H2D bytes. That secondary comparison has no historical
full-score hashes or independent translation quality labels.

| Full WMT panel, bytes | Resident | Streamed |
|---|---:|---:|
| Whole-process peak PyTorch allocated | 376,358,912 | 300,701,696 |
| Setup / source / decode peak allocated | 323,980,288 / 368,997,376 / 376,358,912 | 248,323,072 / 300,602,880 / 300,701,696 |
| Peak reserved by PyTorch | 402,653,184 | 329,252,864 |
| Peak host cgroup, 4 GiB/no swap | 1,015,066,624 | 993,984,512 |
| Encoder block file / H2D, after setup | 0 / 0 | 19,371,393,024 / 19,368,247,296 |
| Decoder optional file / H2D, after setup | 1,719,705,600 / 2,129,723,392 | 1,719,705,600 / 2,129,723,392 |
| Guest process reads, source / decode intervals | 5,779,456 / 1,730,109,440 | 19,371,585,536 / 1,719,705,600 |

Peak allocated decreased by **72.15 MiB (20.10%)**; both whole-run
peaks occurred in decode, after the source workspace was gone in the
streamed case. This is not total GPU VRAM. Exactly 1,536 authenticated
encoder block reads, six per source and zero during target decode.
Each source paid 75,669,504 requested file bytes. Neither guest reads
nor O_DIRECT proves physical NAND traffic under WSL. No timing from this
instrumented run, no claim against an external system or full FP32 model.

Reproduction: use worker `15bf121` and the launcher above, adding
`WMT_STUDY/free-v1/views/free.json` as the eighth argument. For CPU
replay, run `scripts/audit_marian_full_stream.py CORE OUT META_SHA RESIDENT_SHA
STREAM_SHA --wmt`; the optional `scripts/compare_marian_full_history.py OUT
WMT_STUDY/unpack-v1/fused/stream/p0 VERIFIED_SHA` checks the older run.
Use a complete source checkout, not just an overlay on PYTHONPATH.
Both reports reproduced byte for byte on Mac and WSL. [Pinned run
digests](evidence/marian-full-translate.sha256). No model weights in Git.

### Next measurement: does the memory saving cost first-token latency?

Keep both implementations, GPU 0, physical reads, 4 GiB no-swap scope
and the same 256 source IDs. Four new separate workers: resident then
streamed (forward order), streamed then resident (reverse). Warm up on
the first two canonical inputs in each worker, exclude those warm-up
visits, reset sentence-local cache tags before every measured input.
Measure setup separately. Primary endpoint: paired source admission to
first emitted target ID (TTFT; includes all source-block reads). Also
report total ms/source, continuation ms/token and p50/p95, traffic and
peaks. Do not put full-vocabulary CPU hashes, evidence-only fences or
log writes inside the timed intervals. Recheck every generated ID, stop,
band, range digest and transfer against this qualified run after timing;
reject mismatched runs. Report both paired round ratios and a paired
95% document bootstrap interval (170 documents, 5,000 draws, seed
620429); claim a direction only when the interval and both rounds agree.
Report a latency penalty if observed.

### Clock result: the RAM-to-GPU pipeline does not make this encoder faster

Four new WSL2/ext4 RTX 4090 GPU 0 processes, driver 610.88, torch
2.7.1+cu126, eager FP32, no TF32, two CPU threads, batch one and 4 GiB
no-swap host each. Original source order for R/S, reverse order for S/R.
The first two canonical sources warmed each process before all 256 scored
requests. No process overlap. The four workers reproduced every scored
and warm-up ID, stop, band, verified extent and file/H2D charge against
the full-score qualification. All four had 17,464 scored target positions;
no reference scoring or full-vocabulary CPU copies were timed.

| Endpoint | Resident mean / p50 / p95 (ms) | Streamed mean / p50 / p95 (ms) | Two streamed/resident round ratios | Pooled ratio [95% document interval] |
|---|---:|---:|---:|---:|
| Admission to first ID | 10.77 / 10.55 / 12.60 | 63.44 / 62.83 / 67.72 | 5.886 / 5.890 | 5.888 [5.840, 5.933] |
| Inter-token, excluding first | 5.816 / 5.732 / 7.201 | 5.911 / 5.812 / 7.413 | 1.010 / 1.023 | 1.016 [1.010, 1.023] |
| Admission to final ID | 401.70 / 391.84 / 828.71 | 460.80 / 441.24 / 902.26 | 1.141 / 1.154 | 1.147 [1.133, 1.163] |

All three endpoints classified **slower**. About 89% of the 59.10 ms mean
extra time per sentence occurred before the first token (+52.66 ms).
This includes opening, reading, authenticating and transferring six FP32
blocks, preparing and releasing the arena, and model computation; it
does **not** isolate SSD service time. No encoder blocks were read after
the first ID; the +0.096 ms continuation difference is an observed
inter-token difference, not evidence of decoder disk paging. The two
rounds used the same one GPU; bootstrap uncertainty is across documents.

Per arm, 512 scored TTFT/total samples and 34,416 continuation gaps.
Setup (includes weight verification and upload, excludes process launch
and CUDA init) was 2,365/2,337 ms resident and 2,003/2,013 ms streamed.
Allocator peaks reproduced the prior full-score result in both orders:
376,358,912 vs 300,701,696 B allocated; 402,653,184 vs 329,252,864 B
reserved. Host peaks by period: 1,043,525,632; 978,857,984; 978,546,688;
1,042,141,184 B. Per scored panel the encoder paid 0 vs 19,371,393,024
file B and 0 vs 19,368,247,296 H2D B. Decoder bytes were unchanged;
guest reads exactly matched requested encoder + decoder file bytes in
all four periods. These are not physical NAND counters.

Reproduce with the WMT launcher above plus `--clock`. Use
`scripts/audit_marian_translation_clock.py roster WMT_PANEL > OUT/documents.json`
outside the worker; it authenticates the panel and emits only the pinned
ID-to-document map. Replay with its `audit OUT QUALIFIED_WMT_OUT PERIODS_SHA`
subcommand. [Archive pins](evidence/marian-full-placement.sha256);
Mac and WSL produced identical summaries.

### Registered capacity test, distinct from the latency clock

Does the source-streamed model finish a request panel the resident
implementation cannot finish at the **same enforced allocator limit**?
Use the exact qualified full-score WMT worker, batch one, all 256 sources
in canonical order, fresh scopes, 4 GiB host/no swap, GPU 0. Four separate
processes: 336 MiB resident then streamed, 448 MiB streamed then resident.
Limits are illustrative, chosen from the earlier measured reservation
range (314/384 MiB); not a blind threshold-discovery study. Before model
setup verify the native PyTorch limit by readback and a small allocation,
a cap+1 MiB denied allocation, and another small successful allocation.
Reset the probe peak and record subsequent allocator OOM counts. Do not
reserve filler VRAM, page KV, reduce sequence caps or retry at a new limit.
Record setup/source/decode and the number of finished sources if allocation
fails. Host OOM, unrelated exceptions and missing observations invalidate
the experiment; a device-wide OOM is not evidence of an allocator limit.
For every completed translation compare the complete score/ID/stop/route
and I/O history with that arm's sealed unrestricted run. The specific
capacity claim requires narrow resident rejection, narrow streamed
completion and **both** wide controls completing exactly, with peak
reserved within the respective cap. Report negative results as such.
This is a PyTorch allocation budget, not a hard cap on the 4090, a sweep
for the minimum required memory, or a speed comparison.

### Capacity result: one placement finished the panel at 336 MiB

**All four registered controls behaved as required.** Each process
demonstrated a successful 1 MiB request, a rejected cap+1 MiB request
and a second successful 1 MiB request before setup. The following are
model-run outcomes, excluding those probe allocations:

| PyTorch cap | Encoder | Sources finished | Verified target IDs and full score rows | Peak allocated / reserved (MiB) |
|---|---|---:|---:|---:|
| 336 MiB | Resident | 0/256 | 0 | 310.03 / 312 |
| 336 MiB | Streamed | 256/256 | 17,464 | 286.77 / 314 |
| 448 MiB | Streamed | 256/256 | 17,464 | 286.77 / 314 |
| 448 MiB | Resident | 256/256 | 17,464 | 358.92 / 384 |

Narrow resident setup succeeded; its **first source encoding** reported
one additional native allocator OOM, with 23,672,651,776 B of device
memory still free afterwards. A refused allocation does not contribute
to peak allocated or reserved. No host OOM or swap. This is a stopped
run, **not** 256 independent rejections. All three complete processes
verified the same unrestricted per-source hidden/output score hashes,
IDs, stop flags, band choices, residency and byte receipts. No partial
result was substituted. Same environment as the clock, no warm-ups;
no timings compared within these cap processes. The benefit demonstrated
here is the ability to finish under a tighter engine budget, not proof
that a full-sized external model can run on a physical 336 MiB GPU.

Append `--capacity` to the WMT launcher; optionally point
`HARPQ_ME1_EXISTING_CORE` at the qualified WMT fixture to reuse its
checksum-verified stripped core instead of creating another copy. Replay:
`scripts/audit_marian_capacity.py CAP_OUT QUALIFIED_WMT_OUT PERIODS_SHA`.
The WSL and Mac decision files matched byte for byte. [Run digests](evidence/marian-full-placement.sha256).

### Prospective host-tier screen

Can a bounded RAM tier avoid repeated encoder reads without adding a
second GPU block or preloading weights? Replay all six physical block
visits for every source from the qualified WMT run (canonical, cold,
256 sources, no warm-ups). Compare zero retained blocks, three host
slots with insert-on-miss LRU, and the same three slots with admission
on demand for blocks 0, 2 and 4 only. No future inputs, cross-request
activations, extra reads or changed H2D. Charge full padded records to
the host budget. Because a source visits six distinct blocks once, at
most the three present at its entry can be served without a file read;
the first source has none. Enable a *physical* three-slot test only if
replay recovers the parent file/H2D receipt at zero slots, and bypass
meets this cold-start lower bound with ≥45% fewer file bytes than both
zero and ordinary LRU. A forecast is not measured SSD traffic or TTFT.

**Screen passed on sealed visits, not a physical cache run.** From a cold
start, three slots with insert-on-miss LRU yielded **zero hits**: each
new source evicted the tail of the last one before reaching those blocks.
Retaining only 0/2/4 on first demand attained the exact lower bound of
771 file reads vs 1,536 for both other policies (−49.80%). Forecast file
bytes: 9,723,531,264 vs 19,371,393,024; H2D remains 19,368,247,296 B
for all three, because no encoder weights persist on GPU across inputs.
The 37,834,752 B of retained host records are an additional capacity
cost, not free RAM. Replay: `scripts/screen_marian_encoder_host.py
QUALIFIED_WMT_OUT`; both hosts produced the same digest.

**Next physical gate:** all 256 canonical WMT sources, no warm-up, one
streamed GPU block, actual 336 MiB PyTorch and 4 GiB no-swap host limits,
three fresh workers: zero retained host blocks, three LRU slots, three
fixed-admission slots. Begin cold and never preload; only actual demand
may populate the bounded private RAM slots. Verify the entire record
with SHA-256/CRC32C on each use, including RAM hits, so this isolates
read avoidance from skipped authentication. Charge alignment slack and
temporary pinned staging separately. Require the full-score receipts of
the parent, the forecasted counts/bytes and ordered residency source on
each block, unchanged H2D, no encoder reads in decode and no additional
GPU weight slots. Only after physical equivalence should a matched TTFT
clock decide whether read avoidance actually helps. No new weights/data.

### Physical host-tier result: selective admission reaches the read floor

All three cold WMT runs finished within the real 336 MiB allocator cap,
4 GiB host / no swap, using a single 12,609,536 B device block at a time.
Same FP32 encoder, W4/W6 decoder and GPU KV, WSL2/ext4, RTX 4090 GPU 0,
driver 610.88 and torch 2.7.1+cu126. Every completed source matched its
sealed hidden state, all 17,464 complete score rows and IDs, stop flags
and 104,784 decoder selections. Hits still authenticated the full frame.

| Per 256 sources after setup | No retained blocks | Three LRU slots | Three slots admitting blocks 0/2/4 |
|---|---:|---:|---:|
| Encoder direct file reads / RAM hits | 1,536 / 0 | 1,536 / 0 | 771 / 765 |
| Encoder file bytes (also guest source reads) | 19,371,393,024 | 19,371,393,024 | 9,723,531,264 |
| Encoder H2D bytes | 19,368,247,296 | 19,368,247,296 | 19,368,247,296 |
| Retained pinned arena including alignment slack | 0 | 37,838,847 B | 37,838,847 B |
| Peak host cgroup | 980,455,424 B | 1,046,257,664 B | 1,046,728,704 B |

The first request read all six blocks; each subsequent request read
only three in the selective arm. This is the encoder read minimum for
this configuration: a source needs six distinct blocks, at most three
can already be in private RAM, and no GPU block is retained across
sources. From an empty start the lower bound is
`6 + 255 × (6 − 3) = 771`. Plain LRU misses because five other blocks
are accessed between two demands for the same block. The even-numbered
blocks have no special model importance here: any fixed three reach
the same byte bound on this cyclic, equal-size access sequence. That
argument does not transfer to a routed expert trace.

Actual additional retained frame bytes
were 37,834,752 plus 4,095 B raw alignment allowance. All modes also
used a separate 12,615,679 B temporary pinned allocation (12,611,584 B
frame plus 4,095), released at the end of source encoding. All three
peaked at 300,701,696 B allocated / 329,252,864 B reserved on GPU.
No encoder reads in decode. Decoder file/H2D remained 1,719,705,600 /
2,129,723,392 B. The RAM tier therefore cut encoder file demand
**49.80%** without reducing H2D or changing a model decision. File bytes
are guest/requested extents, not physical NAND counters. Counting both
encoder blocks and decoder packets after setup, requested file traffic
fell from 21,091,098,624 to 11,443,236,864 B (−45.74%); counted H2D
stayed 21,497,970,688 B. This full-score pass was not timed.

Reproduce with the WMT launcher plus `--host-tier`; replay using
`scripts/audit_marian_encoder_host.py OUT QUALIFIED_WMT_OUT PERIODS_SHA`.
The parent remains the unrestricted score qualification and the
stored cold screen is not used in place of physical receipts. [Pins](evidence/marian-encoder-host.sha256).

### Conditional clock for the host tier (registered before timing)

Only if all three full-score physical workers pass: six fresh 336 MiB
GPU allocator / 4 GiB no-swap host workers, one GPU, keeping the same
verified-on-every-use arithmetic and storage path. Zero, LRU, bypass
in canonical source order, then bypass, LRU, zero in reverse order.
Each worker starts empty, warms on the first two canonical sources, then
times every one of the 256 sources. Keep host weights across requests,
but clear decoder band cache tags for every source. The bypass clock
therefore expects three file reads per **measured** source (768 total),
not the cold qualification's 771. Include warm-ups in correctness checks
but not timing means. Primary endpoint: TTFT of bypass against **both**
zero and LRU. Require in both comparisons ≥10% lower mean in each
round, an upper paired 95% document-bootstrap ratio below one and no
worse pooled p95. Preserve token/stop/band/byte and bounded-memory
gates. Report total ms/source and continuation ms/token descriptively,
plus round ratios, mean/p50/p95 and paired document intervals (5,000
draws, seed 620429). These are two temporal repeats on the same GPU.
A byte-only benefit or failure against either control is not a TTFT win.

### Clock result: fewer reads and a shorter first-token wait, below the joint target

All six WSL2 GPU-0 processes completed. All 256 measured sources per
period reproduced the qualified token IDs, stop decisions, selected
packets and decoder traffic; the two warm-ups were verified but excluded.
Same model, hardware, limits and authentication as the cold host-tier
gate above. Setup (1.94–2.03 s per process) is outside the timings.
Every period reached 286.77 MiB allocated / 314 MiB reserved on GPU.

| Streamed placement | Measured encoder reads / period | TTFT mean / median / p95 (ms) | Continuation mean (ms/token) | Translation mean (ms/source) |
|---|---:|---:|---:|---:|
| No retained encoder blocks | 1,536 | 63.77 / 63.29 / 67.60 | 6.007 | 467.53 |
| Three LRU slots | 1,536 | 66.07 / 64.77 / 74.47 | 6.312 | 490.35 |
| Three selective slots | 768 | 57.52 / 56.96 / 60.94 | 5.944 | 457.10 |

Selective cut mean TTFT by **9.79%** vs no slots (round ratios
0.9099 / 0.8944; paired document 95% ratio interval [0.8985, 0.9059])
and **12.93%** vs LRU (0.8882 / 0.8537; [0.8658, 0.8756]). Both pooled
p95s improved. The first ratio vs no slots exceeded 0.90: the registered
joint TTFT gate **failed**, despite shorter observed first-token waits
in both rounds against both controls. Do not tune or repeat this panel
until it passes. Continuation changes were inconsistent by round against
both controls; no decode-speed claim. These three paths all stream the
encoder. This is not a win against a fully resident model or an outside
engine. The two rounds are not independent hardware replications.

For the half-file warm encoder, actual requested and guest weights after
setup (encoder + decoder) were 11,405,402,112 vs 21,091,098,624 B.
H2D remained constant. Reproduce with `scripts/run_marian_full_stream.sh`
and the WMT source-only view, selecting `--host-clock`; verify with
`scripts/audit_marian_host_clock.py CLOCK WMT PHYSICAL CLOCK_LEDGER PHYSICAL_RESULT_SHA`.
Mac reconstructed the exact WSL report from the [pinned raw records](evidence/marian-encoder-host.sha256).
