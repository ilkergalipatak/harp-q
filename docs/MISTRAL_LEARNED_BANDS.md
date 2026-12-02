# Does calibration improve physically grouped eight-band routing?

Development protocol fixed before fitting or scoring. Reuse the same
Mistral-7B-v0.1 checkpoint, donor banks, 4 KiB frames and GPU 0 as
[the channel study](MISTRAL_CHANNEL_BANDS.md). No download, reserve
data, external labels in model workers, or other GPU. Fit only on the
32 × 64 disjoint training inputs validated in the W4 calibration study.

On original BF16-stored teacher hidden states count how often each
SwiGLU channel is in the largest 1,024 absolute activations. Keep a
64-coordinate fixed-seed signed projection of each channel's binary
firing pattern. Frequency control: sort by count (tie: channel ID).
Primary coactivation order: within successive pools of 1,024 channels
in frequency order, seed the highest-frequency remaining channel, fill
its 128-wide packet by highest sketch cosine similarity, repeat. No
dev search or choosing an order based on final logits.

Keep gate W4 and up endpoints unchanged. Pack reordered up rows
losslessly. Refit the down matrix's G2/T4/T6/T8 stages after permuting
its input columns, using original BF16 weights, the original B1 fitting
algorithm and fixed per-matrix dictionary. Verify an identity encoding
against donor frame identities and check NumPy prefix decoding. Relabel
the same 256 exact down coordinates; do not search new exceptions.
Charge map residency and all scales. Eight requested 128-channel sets
per layer; same bidirectional up/down joint extents. Controls: original
8/dense; random, frequency and coactivation routing on old weights
(logical diagnostics); new quantized weights with original 8, coactive
8, no refinements and full refinements. Do not attribute a changed
full-coverage endpoint to routing.

Primary: new physical 8 vs original physical 8 paired upper 95% NLL
<0, external Q4_K_M upper relative PPL ≤+1%, and warm reads ≤430 MB at
the 4 GiB cap. Use 64 development windows, 3,072 suffix targets and the
frozen 10,000 paired window draws. Independently exercise actual
selected packets on real inputs and distinguish storage-only clocks
from full decode. Passing an internal comparison alone cannot open
the publication reserve or qualify another model family.

For placement reserve two operational int64 direction tables (all 32
layers) on both host and GPU, plus 1 MiB framed maps and 2 MiB serialized
new-catalog allowance on the host. Keep the pre-existing workspace and
exact-page deductions. Measure eight actual token routes at both caps,
fresh process and forward/reverse order; exclude one warm-up each. Also
test absence of the entire optional bank at layer 0 and wrong otherwise
well-formed bundle content at layer 17, with fixed healthy layer inputs:
both must use mandatory G2 rather than apply a partial up/down pair.

Replication (specified after development scores, before running it):
freeze all nine arms without refitting. Reuse the separate 64-window
activation-diagnostic panel, previously seen by the project but not used
to learn this order. Score only its input tokens in the GPU worker;
restore suffix labels in the offline auditor. The replication asks
whether new8 beats old8 with a paired upper 95% NLL below zero. The
development Q4 scores must not be reused as its external reference.
After the nine replication arms, run a separate untimed Q4_K_M worker
on these same inputs, using the existing pinned llama.cpp control;
report it descriptively without re-selecting any arm.

Mechanism follow-up (before these role runs): on both panels repeat
new8 and new-full. In two unpaid diagnostic arms, upgrade every up
channel to its existing W4 endpoint, or every down column to its T8
endpoint, separately. Still compute the eight selected groups from the
cheap up and real gate on each arm's own causal history. Compare NLL
against new8 and across the two interventions. These are measurements
of headroom, never candidates with the original eight-packet price.

## Outcome on Windows / WSL2, 2 December 2026

**Internal replication: yes. External joint quality/traffic gate: no.**
Full Mistral-7B-v0.1, 32 layers, frozen attention and gate, unchanged
train/test tokenization. Each panel is 64 windows × 48 scored targets
(positions 16–63); final targets restored after inference. Panels and
the 32-window fit are disjoint in corpus spans and 16-grams. Neither
panel is publication confirmation. The external comparator on the second
panel was run separately, not borrowed from the first.

| Method (lower perplexity is better) | Development | Separate diagnostic panel |
|---|---:|---:|
| Conventional llama.cpp Q4_K_M | 11.9734 | 13.3127 |
| Original bands, 8 selected | 16.1001 | 16.9406 |
| Original bands, full refinement | 12.0001 | 13.3059 |
| Random groups, original weights (logical) | 16.1198 | 17.2217 |
| Frequency groups, original weights (logical) | 13.6203 | 14.8540 |
| Coactivation groups, original weights (logical) | 13.6613 | 14.9204 |
| Refitted weights, original eight-group routing (logical) | 15.2421 | 16.0605 |
| **Refitted physical groups, 8 selected** | **13.6105** | **14.7692** |
| Refitted physical groups, no optional children | 536.8481 | 532.1181 |
| Refitted physical groups, full refinement | 12.0077 | 13.2801 |

Relative PPL vs original eight groups: **−15.46%** (61/64 windows;
one-sided paired 95% upper −13.50%) and **−12.82%** (56/64; upper
−10.93%). Vs Q4 the upper bounds are **+16.53%** and **+13.66%**;
the development limit was +1%. Even the refitted dense endpoint
missed that development limit narrowly (+1.060% upper); it passed
on the other panel (+0.540%). Do not attribute all the gain to
coactivation: simple frequency grouping was slightly better on both
panels **on the original weights**. Only the new8 physical order
was actually packed and read in the new eight-band I/O measurements.

### Where is the remaining quality loss?

| Matched role intervention (unpaid) | Development PPL | Replication PPL |
|---|---:|---:|
| Paid eight-packet control | 13.6105 | 14.7692 |
| Full W4 up; down still refines eight groups | 12.6771 | 14.0305 |
| Full T8 down; up still refines eight groups | 12.7542 | 13.7964 |
| Both endpoints fully refined | 12.0077 | 13.2801 |

All four control predictions (two controls × two panels) reproduced
the earlier compact logits exactly. Either isolated upgrade lowers
loss on both panels (one-sided upper relative PPL vs new8: up
−5.37% / −3.67%; down −4.97% / −5.30%). Their rank **reverses**.
Neither buying only down precision nor buying only up precision
closes the gap. There is no basis for naming a single dominant role.

Next falsifiable experiment: use the existing 2,048 fit inputs to
calibrate cheap **unselected** up and down responses, separately and
together; keep the high endpoints, router and data splits frozen. A
byte screen with two FP16 gains per channel in one framed page per
layer (61,440 × 32 = 1,966,080 B, conservatively reserved in each
pool) increases 4 GiB mandatory reads to 299,630,592. This makes eight
groups **446,431,232 B/token**, over the cap; seven would be
428,081,152. Compare against seven with no gain tables and the incumbent
paid eight, including an identity-gain control. These are placement
calculations, not measured gains or timings. Do not open publication
reserves or promote to another family on this result.

### What was physically read

Map overhead reserved: 7,340,032 GPU and 10,485,760 host bytes; 32
serialized coactivation maps cost 1 MiB cold, not again per warm token.
Mandatory warm traffic therefore grew by 16,646,144 B (4 GiB) or
16,056,320 B (2 GiB) vs the previous placement. Each selected up/down group adds one
573,440-byte extent. Eight per layer costs 146,800,640 B/token across
32 layers, with no assumed optional cache hits.

| Host RAM cap (no swap) | Mandatory guest B/token | Total guest B/token | Calls/token | Read mean / p95 |
|---|---:|---:|---:|---:|
| 4 GiB | 282,984,448 | 429,785,088 | 392 | 59.83 / 60.35 ms |
| 2 GiB | 2,082,799,616 | 2,229,600,256 | 1,318 | 300.37 / 300.89 ms |

The smaller wide-cap figure is only 214,912 bytes below the registered
430 MB limit. Eight distinct actual token routes, forward and reverse,
one excluded warm-up per process, 16 timed reads of the working set per
cap; 8 reader lanes, max 2 MiB/syscall. Exact sums match Linux
`/proc/self/io` guest-direct charges. Not physical NAND telemetry,
H2D timing, or end-to-end decode latency. The quality oracle materializes
one layer at a time for batch 64 (6.43 GiB peak reserved GPU memory);
it does not implement a batch-1 4 GiB-VRAM serving configuration.
The budgeted working-set sweep times **reads only**, not that oracle.

The independent one-token GPU replay on actual row-0/position-16
operands applied exactly 256 of 256 selected joint packets; no
unselected child read. Maximum relative L2 error across all 32 up,
intermediate and down vectors: 1.34e−6 (threshold 2e−5). With an
absent layer-0 bank and layer 18's genuine file mounted in place of
layer 17's, 8 requests were absent, 8 failed identity and 240 applied.
Both affected layers separately matched a float64 CPU base-only oracle;
unaffected layer outputs were bit-identical. These are isolated FFN
replays on fixed real layer inputs, not a faulted full-text generation.

### Provenance and repeatability

Windows host, WSL2 6.6.87.2, guest ext4, single RTX 4090 (GPU 0),
driver 610.88, torch 2.7.1+cu126, CUDA 12.6, Transformers 4.51.3.
Fitting uses counts/sketches of the 2,048 BF16-stored teacher inputs;
scoring is causal, TF32 off. The `fit` artifact, the two source shards,
identity re-encoding of all 32 × 4 original down files and first-stripe
all-prefix CPU checks bind the refit. Base packets remain runnable.
Production formats and defaults are unchanged.

**Keep the sealed map with the checkpoint.** WSL re-fit all 64 map files
bit-for-bit from the saved statistics. Across the Mac and WSL numerical
libraries, naive refitting gives identical frequency order, but cosine
ties make 21/32 fresh coactivation maps byte-different. Only two channels
cross a packet boundary (layer 29); even an in-packet reorder changes
serialization. Mac replay uses the original authenticated permutations;
it independently checks the seed, pool, scores and eligible top channels
by integer sketch dot products, allowing only floating-point roundoff
at ties. Do not advertise cross-BLAS bit-identical retraining.

On the prepared WSL host use `bash scripts/run_learned_bands_wsl.sh PHASE
ROOT STUDY [PIN]` from a fresh study with this source in `STUDY/src`.
Order: fit, bank, score (catalog SHA), physical and fallback (score SHA),
io-1 through io-4, gate (catalog SHA), gate-q4, isolate and isolate-gate
(catalog SHA). For gate phases write the first 64 input IDs of the
authenticated gate.npy as little-endian int64 at `STUDY/check-inputs.i64`
(SHA in `GATE_INPUT`); never mount its last targets into workers. Jobs
refuse to reuse an output directory. No new download or native Ubuntu.
Verify on Mac or WSL without model weights:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/audit_learned_bands.py \
  "$STUDY" "$B1" "$W4" "$EXTERNAL_HISTORY" "$FFN_FLOOR" "$CHANNEL_BANDS"
```

[Receipt identities](evidence/mistral-learned-bands.sha256) authenticate
the fine-grained raw archives retained on the two research machines;
no model files or large output in Git.

The portable auditor independently replayed **13 fresh scopes** on Mac
and WSL; all 369 scalar outputs agreed within 3.56e−15. Python suite:
1,616 tests per host, no failures (35 explicit Mac and 26 WSL skips).
CPU-only Mac CTest: 15 passed, 20 platform skips. This checkpoint
does not change production CUDA kernels.
