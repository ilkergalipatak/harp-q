# What does adaptive page selection buy on the same MC1 weights?

The [mixed-position systems experiment](MISTRAL_MC1_TWO_READY.md) changes
when a mandatory packet is fetched. A static selector could share that
packet too. It does not test a quality advantage of adaptive precision.
This protocol isolates page selection; it does not retune the quantizer
or relax the latency gate.

## Frozen comparison

Use the same [down-only MC1 pack](MISTRAL_DOWN_CELLS.md), complete
Mistral-7B, shared weights, certified W4 base and designated down depths
in both arms. Every up projection receives the same **59 eight-page
bands** (472 pages per layer/position) in number, not necessarily in
identity. `micro` selects them from the current activation.
`staticmicro` uses the existing per-layer training calibration vote;
fix its IDs before scoring, never derive them from a held-out activation.
No new weights, external text, fit or parameter sweep.

1. Replay the two *existing* MC1 development arms (64 WikiText-train
   windows of 64 targets; prior experiment compared quantizers within
   selector). Report paired dynamic-minus-fixed NLL, PPL change,
   window wins, one-sided 95% upper bound using 10,000 paired window
   draws (seed 620472). This is descriptive. Do not select, retune or
   omit the fixed arm based on its development result.
2. Score the missing fixed MC1 arm on **all** 512 WikiText and 512
   Shakespeare windows from the sealed external study. Reproduce MC1
   dynamic chunk zero per source and score fixed chunk zero twice to
   check identity; bind every chunk's inputs and original calibration,
   ordered fixed selection and all 32 requested down depths. Reuse the
   verified dynamic and Q4_K_M references for all windows. These are
   already studied texts, not a new holdout. Never pool the two sources.
3. Within each source, group the 512 paired window means into the
   original 32 contiguous strata of 16. Resample 32 strata 10,000 times,
   seed 620474. Claim incremental quality over the calibrated fixed
   control only if the one-sided 95% **upper log-PPL ratio of
   dynamic/fixed is below zero on both sources**, and dynamic still
   passes the registered +1% margin vs Q4 on each. Report fixed vs Q4
   against the same margin, absolute PPLs, bounds, window/stratum wins
   and failures regardless of direction. No quality conclusion from
   the small scheduling pair.
4. Do not price static as forced reload. In a later *physical* ablation
   its unchanged page set may retain the verified bundle in the existing
   compressed scratch; invalidate on layer or parent-chain change.
   Compare both placements at the same two cgroup/allocator limits,
   disclose any extra stored index/weight files, and price real misses,
   submitted H2D, memory and clocks separately. Until measured, the
   two quality arms' equal page quota does **not** mean equal I/O.

## Existing development scores, re-audited

Same MC1 weights and 4,096 targets: PPL was **18.0697 dynamic vs
18.2406 fixed**. Paired mean dynamic-minus-fixed NLL was −0.009412
nat/token, or −0.937% PPL; the one-sided upper bound was −0.437%.
39 windows improved, none tied, 25 worsened. Both arms executed 224
projections and selected 472 pages per layer/position. This is a
within-pack contrast, not two trained models and not a new GPU run.
Mac and WSL reproduced the same JSON from `down-cell-dev-v1/cells/result.json`
using `scripts/audit_mc1_selector_development.py DOWN`.
[Evidence](evidence/mistral-down-cells.sha256). The previous external
study scored only the dynamic MC1 arm. The separate run below adds the
missing fixed arm on exactly the same windows.

## External result: adaptive selection passed both quality gates

Full Mistral-7B-v0.1 on WSL2/ext4, single RTX 4090 GPU 0, driver
610.88, PyTorch 2.7.1+cu126, Transformers 4.51.3. Twenty fresh isolated
4-GiB/no-swap scopes, including the six registered controls. Maximum
observed cgroup peak reached 4 GiB; no OOM or OOM kill. This is **host**
memory, not whole-device VRAM. One deterministic teacher-forced forward
per scope, batch 64 × context 64, eight CPU threads, TF32 disabled.
No warm-up or latency measurement: timing is not an endpoint.
Both new dynamic controls reproduced their sealed MC1 records exactly;
both independent fixed duplicates matched their first runs. Every fixed
chunk used the original ordered calibration bands in every layer, the
same down depths, 224 projections and 5,396,496,384 aligned reference
weight bytes per forward. This dense quality oracle does not measure the
cost of fetching only the selected pages online.

Lower PPL is better. Parentheses are the preregistered **one-sided 95%
upper** relative PPL changes, not symmetric confidence intervals.

| Source (512 windows each) | PPL dynamic / fixed / Q4_K_M | Dynamic vs fixed (upper) | Dynamic vs Q4 (upper) | Fixed vs Q4 (upper) |
|---|---|---:|---:|---:|
| WikiText | 18.4893 / 18.6621 / 18.5567 | −0.9260% (−0.7263%) | −0.3629% (+0.0296%) | +0.5684% (+0.9221%) |
| Shakespeare | 20.7155 / 21.0242 / 20.8902 | −1.4683% (−1.3128%) | −0.8363% (−0.3529%) | +0.6414% (+1.1237%) |

Dynamic beat fixed in 335 / 376 windows respectively and in all 32
stratum means in **each** source. Mean paired NLL differences were
−0.009303 and −0.014792 nat/target; upper limits −0.007289 and −0.013214.
Dynamic vs Q4 won 252 / 286 windows and 22 / 24 strata; fixed vs Q4
won 224 / 237 windows and 11 / 12 strata. Dynamic satisfies the +1% Q4
noninferiority margin on both. Fixed satisfies it on WikiText only;
its Shakespeare upper bound exceeds +1%, which **does not** prove its
true degradation exceeds +1%. WikiText does not establish dynamic
superiority to Q4. These 65,536 targets were not used to fit the
selector, but they are previously studied corpora; no new holdout,
hardware generalization, latency or quality–latency Pareto claim.

The independent Mac replay reproduced the controls byte for byte. Every
loss, NLL bound, count and decision in the full report matched; only the
Shakespeare fixed/Q4 upper bound converted to percent differed by one
floating-point step (2.22e−16 percentage points). See the
[artifact ledger](evidence/mistral-down-cells.sha256)
under `static-mc1-v1/external-v1`. A shell expansion initially produced
an empty final ledger (retained as `empty-first-ledger.sha256` on WSL);
the successful seal names all 20 original result files explicitly.
No GPU worker was retried or selected based on its outcome.
After the GPU run, a separate CPU audit on WSL read all 8,388,608,000
bytes of the Q4 FP32 logits, verified the real executable and GGUF
hashes, and recalculated the target losses. It reproduced the original
raw-reference SHA-256. This audit is not part of the 4-GiB worker memory
claim. All 1,382 Linux regression tests passed without skips; Mac ran
the same suite with 33 explicit platform skips and passed its native
CPU checks. No weights or raw logits were copied into Git.

## How to reproduce the external control

Use the original two sealed panels, original MC1 pack, layer depths and
calibration map from the [external down experiment](MISTRAL_DOWN_CELLS.md).
On the isolated GPU 0 WSL host set `HARPQ_DOWN_CELL_PIN` and
`HARPQ_SECOND_SEAL` to the published pack and Shakespeare seal.
`DOWN/static-mc1-v1/external-v1/src` is the frozen worker checkout.
Each chunk contains 64 rows of 65 IDs (64 inputs and 64 shifted targets).
Use the registered order from `harpq.mc1_selector_contrast.jobs()`; never
reuse an output directory. The following is the command for **one** arm:

```sh
bash scripts/run_mistral_cells_wsl.sh cells "$ROOT" "$DOWN" "$PANEL" \
  "$MODEL" "$ORIGINAL_PACKS" "$CRC_SO" "$LANG/fit/maps.npz" "$PY" \
  down "$SOURCE" "$CHUNK" "$TAG"
```

`SOURCE` is `wiki` or `play`; binary panels come respectively from
`CONFIRM/panels` or `CONFIRM/second-source-score-v1/panels`. Seal the
worker source archive and all six control receipts into `controls.sha256`
before releasing the remaining chunks. The `--controls` audit requires
all six, with byte-bound historical references, matching ordered band
hashes, per-window scores and down depths in distinct cgroups. A duplicate
is an identity check, not additional evidence for a quality sample.
Then seal the source archive and the full 20 result receipts in
`scores.sha256`. Keep the pinned development JSON alongside these ledgers.
The CPU auditor needs the historical receipts and maps, not model weights:

```sh
PYTHONPATH=src:scripts python scripts/audit_mc1_static_external.py \
  "$DOWN" "$EXPERIMENT" "$CONFIRM" "$LANG" "$ANCHOR" "$CONTROLS_SHA" --controls
PYTHONPATH=src:scripts python scripts/audit_mc1_static_external.py \
  "$DOWN" "$EXPERIMENT" "$CONFIRM" "$LANG" "$ANCHOR" "$SCORES_SHA"
```

## Physical comparison: what to expect before timing

Replaying the [sealed row-256 midpoint generations](MISTRAL_MC1_REPLICATION.md)
gives a concrete prediction for two real 16-token prompts and up to four
emissions. These are **not** the 1,024 quality windows. On each physical
tape price one 1,933,312-byte compressed scratch slot for **both** selectors.
A hit requires the same layer, authenticated W4 ancestry and entire sorted
set of 472 pages. Sharing a subset is not a hit. No added file, no second
slot, no retention across requests. No active KV goes to storage.

The existing dynamic worker really loaded 512 optional bundles in prefill
and 32 per decode. Its observed sets give **zero** hits even if allowed
the slot. On the fixed plan the same request order gives 32 misses and
480 hits during prefill, then 32 misses and **zero hits on every decode
step**: the next use of a layer is separated by the other 31 layers.
Conditionally on the same work geometry, prefill file/H2D would be
4,974,051,328 / 4,860,280,832 bytes vs measured dynamic
5,902,041,088 / 5,788,270,592; a difference of 927,989,760 bytes
(885 MiB) in each direction. Forecast steady-decode difference: zero
payload bytes, **not** necessarily zero time; extent count and selecting
the rows still cost time. No physical fixed read, latency or new quality
result is obtained by this calculation.

The same byte count does not imply the same number of reads. The trace
also checks each dynamic miss against the observed count of contiguous
file reads. Across the three decode steps, measured dynamic read requests
were 1,186 / 1,209 / 1,138 (WikiText) and 1,309 / 1,353 / 1,291
(Shakespeare), identical across caps. The fixed map would require **526**
per step in either source. In prefill the respective measured dynamic
counts were 18,924 and 19,930, versus a predicted 526 fixed with retention.
These are I/O requests, **not** submission syscalls, NAND transactions or
clock measurements. Count actual requests and completions in the physical
replication rather than inferring speed from this layout advantage.

Repeat with `scripts/screen_mc1_selector_slot.py DOWN CONFIRM LANG ANCHOR`.
It revalidates the four archived physical tapes and the two original
oracles, including the distinction between decisions at issue time and
recomputing the full history. Mac and WSL reproduced the same report.

Next physical qualification: keep row 256, 16 prompt IDs and the four-token
horizon; allow natural EOS and disclose any shortened or divergent trajectory.
Run a fixed dense independent oracle per source, forced-reload fixed
as the numerical control, and fixed/dynamic with the same one-slot allowance
at 2/4 GiB host, zero swap and the original 1,728 MiB Torch allocator
ceiling. Check every ordered page, issued score against its **own** oracle,
per-phase queue receipts, actual file/H2D charge and peak memory. Require
fixed retained vs reload bit equality at both caps and no change to the
old dynamic outputs. Do **not** require fixed and dynamic to emit the same
text. Only after this admission compare fresh counterbalanced READY-to-token
clocks; report prefill, first token, subsequent intervals and completion
separately. Keep this two-prompt systems evidence distinct from corpus quality.

### Clock design frozen before the fresh timing runs

The admission run uses two independent fixed rolling-dense oracles, four
forced-reload fixed workers and eight one-slot workers (fixed/dynamic ×
two sources × two caps). Preserve the real issued rows rather than using a
later recomputation of the prompt as its online oracle. Only if all 14 scopes
qualify, time **16 fresh** one-request scopes: within each cap/source compare
fixed-retain and dynamic-retain back to back, reverse both global order and
arm order on the second pass. All scopes start with empty weight slots/KV.
No additional warm-up forward. Clocks use parent-observed READY to first
token, three subsequent token intervals when present, and READY to final
token. Report model initialization separately, not inside the READY-to-token
clock. Record the worker's measured prefill interval separately; it is not
identical to client TTFT. Recheck scores, ordered pages, output IDs, read
counts and byte bills against each arm's own qualifying run. Multiple
clocks on the same two prompts are repeats, not a general latency distribution.
No post-hoc margin or p95 claim; report wins out of four paired comparisons
per cap and mean time for both arms, including any regressions.

### Physical admission passed at both host budgets

All 14 fresh WSL GPU-0 scopes qualified. No original model shards were
downloaded or mounted in the physical worker. Its 224 projectors fetched
the required authenticated prefixes through the existing compressed
GPU/RAM placement; active KV stayed on CUDA. Both selectors used the
same 1,933,312-byte optional GPU scratch, no optional RAM cache, no
additional weight files. Fixed retention publishes a hit only for the
same layer, verified parent chain and entire sorted set. The dynamic
worker was permitted exactly the same hit. No clock from these scopes
enters the separate timing study.

For each source, the 19 × 32,000 FP32 score bits, all 608 ordered layer
selections and four generated IDs of fixed-retain matched fixed-reload
at both caps. Dynamic-retain reproduced the previous physical MC1
trajectory bit for bit at each cap. Against each policy's independent
issued dense oracle, no greedy, set or order differences; worst maximum
absolute logit error 1.345e−4, worst row-relative L2 1.026e−5. The
two policies happened to emit the same four IDs on both prompts; this
was not required and does not overturn the 65,536-target quality result.
All physical workers peaked at 1,717,567,488 Torch-reserved bytes, not
whole-device VRAM. Separate hard host caps: 2 / 4 GiB, no swap.

| Phase per request | Dynamic-retain: file / H2D bytes | Fixed-retain: file / H2D bytes |
|---|---:|---:|
| 16-token prefill, either cap | 5,902,041,088 / 5,788,270,592 | 4,974,051,328 / 4,860,280,832 |
| Each next decode, 2 GiB | 3,475,251,200 / 3,803,717,632 | 3,475,251,200 / 3,803,717,632 |
| Each next decode, 4 GiB | 1,697,128,448 / 3,803,717,632 | 1,697,128,448 / 3,803,717,632 |

The 885 MiB prefill saving, 480 fixed hits and all misses on subsequent
decode are now **physical** results. The forecast extent counts above
also matched every ring request/completion: 526 fixed vs 1,138–1,353
dynamic per decode step; no claim of fewer bytes in steady decode.
Four of 48 process read-byte deltas exceeded requested file payload,
at most 131,072 B; the remaining 44 matched. H2D counts bytes submitted
to copy, not PCIe hardware counters. Same GPU, driver, software and
eight-thread settings as the external study. Mac reproduced the full
14-scope audit byte for byte including every score/selection archive.

To reproduce, use the previously qualified midpoint launch with
`--mc1-midpoint --mc1-selector fixed-reload`, then `fixed-retain` and
`dynamic-retain`, each with a fresh study directory. Use the original
`rows.sha`, leaf queue and fused CUDA library. With the three arm
directories below `PHYS`, audit via `scripts/audit_mc1_physical_selector.py
PHYS RECEIPTS_SHA DOWN EXTERNAL CONFIRM LANG`. The fresh clock uses
`--mc1-midpoint --mc1-selector-clock QUALIFICATION_SHA` in another empty
directory. Its parent recomputes admission before allowing any clock.

### Clock result: fixed retention wins first-token latency, not corpus quality

All 16 fresh clocks exactly reproduced their own qualifying score bits,
ordered selections, emissions and per-phase forecast file/H2D and read
counts. The two prompts produced four tokens each and finished by horizon.
Three live decode intervals per request. Each cell below is a mean of four
processes per policy (two sources × two orders), in **seconds**. Differences
are fixed relative to dynamic; lower is better.

| Host cap | Metric | Dynamic-retain | Fixed-retain | Change | Fixed faster in matched pairs |
|---|---|---:|---:|---:|---:|
| 2 GiB | READY → first token | 9.833 | 8.072 | −17.91% | 4/4 |
| 2 GiB | Mean subsequent token interval | 1.843 | 1.695 | −7.99% | 4/4 |
| 2 GiB | READY → fourth token | 15.361 | 13.158 | −14.34% | 4/4 |
| 4 GiB | READY → first token | 9.937 | 8.288 | −16.59% | 4/4 |
| 4 GiB | Mean subsequent token interval | 1.338 | 1.333 | −0.41% | 3/4 |
| 4 GiB | READY → fourth token | 13.952 | 12.287 | −11.94% | 4/4 |

Worker prefill means (dynamic / fixed): 9.831 / 8.069 s at 2 GiB,
9.934 / 8.285 s at 4 GiB. Excluded process-launch → READY means:
3.346 / 3.527 and 3.581 / 3.608 s respectively, including worker-reported
model initialization of 0.755 / 0.826 and 0.972 / 1.013 s. Full per-step
intervals are in the sealed clock report. At 4 GiB the much smaller change
in subsequent token latency despite fewer read requests is a useful limit:
these observations do not separate CPU selection, queueing, transfer and
compute costs. Of the 64 measured phase read-byte deltas, 63 equalled the
requested payload; one exceeded it by 131,072 B.

At the same weight budget the adaptive selector improved language quality
on the two broader panels; the fixed selector improved TTFT on these two
physical prompts. Neither establishes an all-purpose winner, an external
engine speedup, performance on Marian/Granite, or a new hardware result.
The clock auditor is `scripts/audit_mc1_selector_clock.py CLOCK PHYS DOWN
EXTERNAL CONFIRM LANG QUALIFICATION_SHA CLOCK_LEDGER_SHA`. Mac replayed the
full clock report byte for byte. [Qualification, clock and test
hashes](evidence/mistral-mc1-selector-physical.sha256). On WSL all 1,388
regression tests passed with no skips; Mac's suite had 33 platform skips
and its native CPU checks passed.

**Next quality hypothesis, registered on the mechanism, not on a
timing winner.** Test one phase policy, not a search over cutoffs:
calibrated bands for the 16 input positions of the existing prompt,
then activation-selected bands for each newly fed token. Both use the
same MC1 weights and 472-page budget. The first generated prediction
comes from prompt position 15 and is therefore fixed-policy; adaptive
decisions start at input position 16. Compute every later activation
and KV on the actual hybrid history. Splicing losses or ranks from the
two existing pure runs cannot establish the result.

Start on the registered 64 × 64 development targets, with fresh pure
dynamic/fixed controls matching the original development receipt. Compute
paired whole-window NLLs and report the two segments separately. Expand
to the already-studied external panels only if the development one-sided
95% upper dynamic-relative PPL change is ≤+0.5% and the fixed-relative
upper change is <0 (same paired draws, seed 620472). Keep both negative
outcomes; do not tune 16, alter the model, or substitute another row.
On expansion keep the same two bounds per source and the +1% external
Q4 margin, original 32 strata/seed. Any physical claim for the hybrid
requires its own executed I/O, score fidelity and fresh clocks. The phase
policy has **not** been measured by the pure-selector comparison.

### Phase-16 development: both prespecified gates failed

Three fresh GPU-0 full-model forwards on the original 64 × 64
development targets (same pack, 224 projections, 472 pages per
layer/position, isolated 4 GiB host and zero swap). Pure fixed and dynamic
reproduced **all** previous window losses, bands and down depths exactly.
The hybrid's 1,024 prompt target losses were bit-identical to fixed;
all 32 prompt band hashes matched the calibration. The following 3,072
targets used live activations from that hybrid history; suffix rank
hashes differed from pure dynamic at 31/32 layers. This is a causal
teacher-forced forward, not generated text or a timed KV-cache traversal.

| Targets | PPL dynamic / fixed / hybrid | Hybrid vs dynamic (one-sided 95% upper) | Hybrid vs fixed (upper) |
|---|---|---:|---:|
| All 4,096 | 18.0697 / 18.2406 / 18.2345 | +0.912% (+1.403%) | −0.034% (+0.159%) |
| First 16 per window | 59.4093 / 61.5024 / 61.5024 | +3.523% (+5.536%) | 0% (0%) |
| Next 48 per window | 12.1521 / 12.1643 / 12.1589 | +0.056% (+0.132%) | −0.045% (+0.212%) |

Hybrid beat dynamic on 22/64 windows, fixed on 35/64. Of the whole-window
+0.009077 nat/target gap vs dynamic, +0.008656 (95.37%) came from the
prompt and +0.000420 from the continuation. Later adaptive decisions
cannot change earlier losses already incurred. The +0.5% upper dynamic
margin and negative fixed-relative upper bound **both failed**: no
external expansion and no hybrid GPU serving clock. Do not optimize the
cutoff on these rows. WSL and Mac produced identical audit JSON; 1,391
Linux tests passed, Mac had 33 explicit platform skips plus native CPU checks.
Use `scripts/audit_mc1_phase.py PHASE_STUDY DOWN LANG RECEIPTS_SHA`.
[Evidence](evidence/mistral-mc1-phase.sha256).

**One separate causal diagnostic, frozen before running its missing cell.**
Complete the two-by-two development contrast: prompt (first 16) and
continuation (remaining 48) independently fixed or dynamic. Reuse FF,
FD and DD above; execute DF (dynamic prompt / fixed continuation) once
on the same model and rows. Require all DF prompt target bits/ranks to
reproduce DD and every fixed suffix band to reproduce FF, at unchanged
depths, graph and bytes. Compare the 48-target suffix NLL within each
prompt policy, within each suffix policy, and report the difference of
differences DD−DF−FD+FF with a descriptive paired two-sided 95% window
bootstrap (10,000 draws, seed 620472). Keep whole-window PPLs visible.
No performance gate, promotion, held-out expansion, retuning or speed
claim from this post-primary diagnosis.

### Crossed development diagnostic: the measurable gap is in the prompt

The fourth independent WSL2 GPU-0 worker completed the same full-model
forward. DF reproduced all 1,024 DD prompt target losses bit for bit and
the ordered prompt ranks at every layer. Its 3,072 continuation positions
used the same fixed bands as FF and the independently reconstructed
calibration at all 32 layers. Whole-window PPL (lower is better): DD
18.069725, DF 18.076831, FD 18.234488, FF 18.240602. Here the first
letter denotes prompt selection, the second continuation selection.

| Contrast on continuation only (dynamic minus fixed) | Mean Δ NLL, nat/target | Paired two-sided 95% interval |
|---|---:|---:|
| Change continuation, fixed prompt (FD−FF) | −0.000447 | [−0.003594, +0.002617] |
| Change continuation, dynamic prompt (DD−DF) | −0.000524 | [−0.003716, +0.002573] |
| Change prompt, fixed continuation (DF−FF) | −0.000483 | [−0.001451, +0.000508] |
| Change prompt, dynamic continuation (DD−FD) | −0.000561 | [−0.001463, +0.000385] |
| Interaction (DD−DF−FD+FF) | −0.000077 | [−0.000359, +0.000208] |

All intervals span zero. This does not establish equivalence of the
continuations, accuracy on generated text, or end-to-end speed for
either hybrid. No external score or clock was opened for them. The
64-window paired draws, all cells and original failed gate were replayed
on Mac, producing byte-identical JSON. Replay:
`scripts/audit_mc1_phase_cross.py CROSS PHASE DOWN LANG CROSS_RECEIPTS_SHA`.
The [ledger](evidence/mistral-mc1-phase.sha256) also pins the portable
replay and Linux regression run (1,393 tests, no skips; Mac: 33 platform
skips, separate native CPU checks passed).

**Next systems replication (pure selectors only, not timed yet).** Ask
whether the *fixed-retain vs dynamic-retain* time-to-first-token finding
on row 256 replicates elsewhere. Freeze zero-based rows 64, 192, 320 and
448 of **each** of the same two sealed 512-row panels (first 16 input IDs,
four-token horizon, no replacing early EOS). Each of these eight 16-ID
prefixes occurs exactly once across the 1,024 rows. These are previously
studied texts, not quality holdouts; none is a row-256 clock prompt.
Keep identical MC1 pack, quota, slots, hard 2/4 GiB host caps and no
swap. Before timing, qualify both policies against their own rank,
emission and score reference and verify file/H2D and ring counts; report
any failure without substituting prompts. For qualified cells, use two
fresh cold-slot passes in opposite arm/global order; keep initialization
outside READY→token. Compare paired TTFT, subsequent token intervals
when present, and READY→last token, plus prefill/decode bytes separately.
Report every row and wins per source and cap (four prompts each), not a
pooled p95 or a claim that the two policies have the same quality.

### Eight-prompt replication: qualification, not timing

Run the same `launch_qcompact.py down-free4` command in a new study
directory, using `--mc1-quarters` in place of the midpoint/selector
options. The driver launches 48 serial WSL GPU-0 scopes: for each prompt
and each selector, one independent 4 GiB dense reference recomputes the
full causal history at each emission, then two streamed workers at 2/4
GiB use live CUDA KV and load the selected weight packets. The audit
compares against the dense logits and ordered ranks *as issued*, not
against a later recomputation of an earlier position. It reconstructs
extent requests and file/H2D payloads at each phase, accounting for a
single verified optional bundle, before checking the observed queues.

First frozen checkpoint: WikiText row 64, six scopes. All four physical
workers generated four tokens, with zero greedy, set or rank differences
against their own issued reference. Max absolute logit error: fixed
0.00011349, dynamic 0.00002626 at both caps. In each cap, fixed saved
885 MiB of file and submitted H2D payload at prefill (480 optional hits),
and saved **zero** payload on all three later steps. Decode read requests:
fixed 526/526/526, dynamic 1,254/1,226/1,366. No wall-clock claim.
Mac reproduced the WSL six-scope report byte for byte. [Checksums](evidence/mistral-mc1-quarter.sha256).

To verify, index `worker.tgz` and the four JSON receipts (`result`,
`stream`, `scope-start`, `scope-end`) per finished registered scope
using `sha256sum`. Keep the `own.npz` and oracle `issued.npz` files next
to their receipts. Run `scripts/audit_mc1_quarter.py ROOT MIDROOT CONFIRM
LANG RECEIPTS_SHA`, with `--through 6` **only** for that prefix snapshot.
A prefix report deliberately has no clock eligibility. The complete
report checks all 48 scopes; timing a prompt/cap requires both policy
gates and bit-identical physical scores and ranks across caps per policy.
Any excluded prompt/cap stays in the reported denominator.

**First two prompts (12 of 48 scopes, not a broad result).** Shakespeare
row 64 fixed-retain passed at both caps (max logit error 0.00003052).
Dynamic-retain generated the same four tokens as its dense reference at
both caps, yet failed numerical admission: max absolute 0.02207565
(limit 0.003), max row-relative L2 0.00112036 (limit 0.0001). Of 19
position/layer rank mismatches, two changed the set. At zero-based input
position 8 the physical worker read band 81 instead of 172 at layer 20,
and 75 instead of 398 at layer 21: eight different pages each. The other
17 mismatches changed order only. The peak error was at position 8;
the largest absolute error for the three incremental inputs was 0.00001240.
This localizes the first observed page-set change, not the reason for a
rank crossing. Exclude both Shakespeare row-64 cap pairs from clocks;
do not redraw or relax the gate. WSL and Mac independently produced the
same 12-scope report. Do not treat a successful clock on a qualified
subset as latency for the excluded requests or as general fidelity.

**Clock execution.** `scripts/finish_mc1_quarters_wsl.sh` indexes the
48 completed scopes and calls the qualification auditor. Its physical
clock launcher requires the SHA-256 of the full report and recomputes it
before executing. Missing or zero admitted pairs cannot open clocks.
If any qualify, run two counterbalanced fresh-process passes. For each
source/cap report the mean of the two repeats *within each prompt*,
then average prompts with equal weight. Report wins/compared and the
qualified rows out of four; a one-token EOS has no decode interval.
Compare file payload and submitted H2D, not inferred NAND/PCIe bytes;
cold weight slots do not imply a cold filesystem or SSD. Rerun the
clock audit with `scripts/audit_mc1_quarter_clock.py CLOCK QUAL MIDROOT
CONFIRM LANG QUAL_SHA CLOCK_LEDGER_SHA SOURCE_SHA`.
Environment: GPU 0 RTX 4090 (24,564 MiB reported), Windows driver
610.88, PyTorch 2.7.1+cu126 / CUDA 12.6, WSL2 kernel
6.6.87.2-microsoft-standard-WSL2, guest ext4, eight compute threads;
one request per fresh process, 16 input IDs, horizon four, no warm-up
forward, initialization excluded from READY-to-token intervals.

**Half-panel checkpoint (24 scopes, four of eight prompts).** The two
row-192 prompts produced different outcomes from Shakespeare row 64.
Both policies reproduced their own four greedy outputs at both caps.
For the dynamic worker **no selected page changed** on either row-192
request. WikiText position 15, layer 17, swapped bands 400/181 at
one-based ranks 24/25; Shakespeare position 14, layer 0, swapped
281/389 at ranks 40/41. File addresses are read in sorted order. Peak
logit errors were 0.00004363 and 0.00013447 respectively; the separate
ordered-rank gate still failed. In the whole checkpoint, fixed passed
8/8 physical runs; dynamic passed 2/8, failed 4/8 on ordering only
and failed 2/8 with actual set changes. All 16 matched their own
emitted IDs; score and rank bits matched across caps for each policy
and prompt. The paired denominator is four distinct prompts, **not**
16 independent prompts. This is not the final admission or a clock.
Mac reproduced the WSL report (see the quarter-study ledger).

**Registered diagnostic of the first true set exchange, not a repair.**
Replay only Shakespeare row 64, dynamic-retain: fresh dense 4 GiB and
physical 2 GiB scopes, after the clocks. Observe the 16-input prefill
*as issued* at position 8, layers 19–22 (preceding control, two
exchanges, following order-only site). Save the model's actual FP32
gate vector, channel permutation, FP64 band energies and ordered 59
bands after each decision. Do not feed any witness or external ranks
back into the forward. Reject the diagnosis if instrumentation changes
any output bit, rank or observed packet bill; the physical policy and
quota must be unchanged. On the same GPU, cross the dense-width-16
and single-position reduction/sort on **each** captured input.
For a one-band exchange, report physical vs dense band IDs, both
cutoff gaps and the signed energy difference for the same pair under
each input. Same-input agreement would locate the discrepancy upstream
of selection, not identify which upstream kernel first changed a bit.
This is post-hoc, with no effect on the locked gate, denominator or
clock eligibility. Run `scripts/finish_mc1_quarter_probe_wsl.sh` only
after the previous pipeline exits. The numerical auditor has an
independent CPU replay and a separate real `--cross-on-gpu` report.

**Why the choice of reference matters (retrospective half-panel replay).**
The dense worker archives both its decisions **when issued** and the
last full-history recomputation of those positions. On Shakespeare row
64 the dense final state selected exactly the physical page *set* at
all 608 sites. That is not what dense selected when the prompt first
ran: at 19 sites the physical order matched final but not issued,
including both true set exchanges. At one more site only the final
order differed. Physical vs final max absolute logit error 0.00003290,
versus 0.02207565 for physical vs issued; dense issued vs dense final
itself differed by 0.02207947. All three histories emitted the same
four IDs. Thus the final-history comparison would conceal both true
page discrepancies, **not** rescue the issued-reference gate. On row
192 the Shakespeare order-only difference also disappeared vs final;
the WikiText order-only difference persisted. Recompute all 24 scopes
with `scripts/contrast_mc1_quarter_histories.py ROOT MIDROOT CONFIRM
LANG QUALIFICATION_SHA --through 24`. This groups each site only once
and compares only common input histories. Mac and WSL reproduced the
report byte-for-byte. It is not a third timed policy.

### One-slot partial-retention transport screen (prospective, not a clock)

The current retain path reuses a **whole identical selection**; a
partial overlap causes all 59 bands to be fetched again. Prior
[layer-major analysis](MISTRAL_FIXED_BANDS.md) counted recurring pages
but did not price the destination copies needed by this MC1 request
schedule. Freeze the following screen before opening the full result.
Use all eight physical histories, including rejected ranks, both policies
and both host caps. Do not change which pages the model requested.
Report unique (layer, band) coverage separately from repeated traffic.

Model one 59-band GPU slot and its same-size pinned host mirror. Within
the same verified layer acquisition, leave common bands at their old
addresses; assign sorted new band IDs to sorted free slots. Reset at
every layer/acquisition boundary. Count exact coalesced source extents
with no overread; this assumes packed aligned reads into existing host
staging and scatter of verified bytes to the mirror. Price at most four
H2D copies over dirty destinations, including clean gaps copied again.
For a fixed slot placement the minimum-byte four-span cover excludes the
three largest clean gaps. Also disclose a one-span control, the actual
whole-bundle file/H2D bills and copy counts. No new packet storage, no
inter-token residual retention across layers, no change to active KV.

Only propose a physical transport experiment if the four-span plan
lowers **total prefill file and H2D bytes by at least 5% each** without
increasing source extent count on every dynamic prompt/cap. Fixed-retain
and subsequent decode phases must remain unchanged in modeled payload.
This is an engineering screen, not a quality or speed gate: it excludes
host scatter, directory updates, fencing, authentication and submission
costs. Reproduce with `scripts/screen_mc1_partial_slot.py QUAL MIDROOT
CONFIRM LANG QUAL_SHA`. It re-audits the original physical receipts.

### Completed eight-prompt qualification

All 48 fresh GPU-0 scopes completed. At 2 and 4 GiB hard host limits the
physical scores and page choices were bit-identical across budgets within
each policy. All physical runs reproduced all four of their own reference
output IDs. Fixed passed all eight distinct prompts at each cap. Dynamic
passed **three of eight**, not six independent prompts. In the table,
differences count position/layer sites against the dense decision **as
issued**, not disagreements between the fixed and dynamic policies.

| Source, row | Dynamic rank differences | Dynamic set differences | Max absolute logit error | Paired clocks |
|---|---:|---:|---:|---|
| WikiText 64 | 0 | 0 | 0.00002626 | both caps |
| WikiText 192 | 1 | 0 | 0.00004363 | excluded |
| WikiText 320 | 0 | 0 | 0.00003624 | both caps |
| WikiText 448 | 1 | 0 | 0.00004673 | excluded |
| Shakespeare 64 | 19 | 2 | 0.02207565 | excluded |
| Shakespeare 192 | 1 | 0 | 0.00013447 | excluded |
| Shakespeare 320 | 2 | 0 | 0.00005209 | excluded |
| Shakespeare 448 | 0 | 0 | 0.00007486 | both caps |

For each 16-ID prompt, fixed read 4,974,051,328 file bytes and submitted
4,860,280,832 H2D bytes; dynamic read 5,902,041,088 and submitted
5,788,270,592. For each subsequent position the two policies had the
same bill: 3,475,251,200 / 1,697,128,448 file bytes at 2 / 4 GiB,
and 3,803,717,632 H2D bytes at either cap. Fixed issued 526 optional
read requests per decode step, dynamic 1,175–1,399. These counters do
not measure physical SSD or PCIe bus bytes. Maximum PyTorch reservation
was 1,717,567,488 bytes (not whole-device memory). The timing subset
is selected by fidelity; it does not estimate latency for all eight.

### Fresh clocks: the first-token effect replicated, the decode effect did not

All 24 eligible GPU-0 clocks passed their own full-score, ordered-page,
traffic and emitted-token checks; all emitted four tokens. Each entry
below averages the two reversed repeats within a prompt before giving
prompts equal weight. Percent change is fixed/dynamic − 1; negative is
faster for fixed. Times exclude process initialization.

| Host cap, source | Qualified / four | First token, fixed / dynamic (ms) | Change | Later interval, fixed / dynamic (ms) | Change | READY to last token change |
|---|---:|---:|---:|---:|---:|---:|
| 2 GiB, WikiText | 2/4 | 8,127 / 9,840 | −17.41% | 1,707 / 1,837 | −7.05% | −13.69% |
| 2 GiB, Shakespeare | 1/4 | 8,181 / 9,802 | −16.54% | 1,700 / 1,850 | −8.15% | −13.50% |
| 4 GiB, WikiText | 2/4 | 8,264 / 10,054 | −17.80% | 1,261 / 1,171 | +7.74% | −11.19% |
| 4 GiB, Shakespeare | 1/4 | 8,319 / 9,964 | −16.51% | 1,337 / 1,275 | +4.85% | −10.59% |

Per-prompt changes (first token / later mean / completion), using both
repeats: at 2 GiB, WikiText 64: −17.16 / −5.44 / −12.98%; WikiText
320: −17.66 / −8.64 / −14.40%; Shakespeare 448: −16.54 / −8.15 /
−13.50%. At 4 GiB: WikiText 64: −18.16 / −5.13 / −14.63%;
WikiText 320: −17.43 / +22.53 / −7.58%; Shakespeare 448: −16.51 /
+4.85 / −10.59%. Fixed won all first-token and four-token completion
comparisons but only one of three subsequent-token comparisons at
4 GiB. Equal decode byte counts do not imply equal latency. This does
not identify the cause of that reversal, compare an external engine,
or establish a quality-matched latency advantage.

### Why Shakespeare 64 changed two page sets

The two fresh untimed GPU workers reproduced the original instrument-free
scores, decisions and logical work. At position 8, both rankers run on
*either identical captured activation* reproduced every one of the 448
FP64 band energies and the same 59 ranks on GPU (four layers × two inputs
× two rankers). These are not exact ties:

| Layer | Natural physical vs issued | Energy(dense-selected) − energy(physical-selected), dense / physical | RMS difference of gate inputs |
|---:|---|---:|---:|
| 19 | identical ranks | — | 2.24e−7 |
| 20 | 172 → 81 at boundary 59/60 | +1.205e−6 / −2.325e−6 | 2.37e−7 |
| 21 | 398 → 75 at boundary 59/60 | +0.001399 / −0.003333 | 5.98e−4 |
| 22 | same bands, different order | — | 8.91e−4 |

The observed mechanism is a sign change in the **incoming** band-energy
margin. The layer-21 input differs more after the layer-20 exchange;
this observation alone does not establish that reversing only the first
exchange would prevent the second, or which operation first introduced
the smaller perturbation. Do not relax the issued-order gate.

**Language consequence, exploratory:** `scripts/score_mc1_prefill_consequence.py
QUAL MIDROOT CONFIRM LANG QUAL_SHA` scores only the 16 common causal
prompt positions against their *shifted source-document* targets, never
the generated continuation or a later full-history recomputation.
These are 128 target occurrences across the eight previously inspected
prompts, not two independent panels per RAM cap. On Shakespeare 64
dynamic, physical minus own issued reference averaged **+0.00005201
nat/target**; the largest absolute target-loss difference was 0.00069413
nat at position 8. All other dynamic prompts had a largest target-loss
difference below 0.000024 nat. That local effect does not certify full
corpus PPL, long generation stability, or equivalence to Q4. WSL/Mac
matched all discrete fields; the largest float-field difference was
9.72e−17 nat (upper bound).

### Partial retention: do not launch the proposed GPU transport

Across all eight dynamic traces at both caps, an idealized one-slot plan
cut total prefill file payload by 6.88–7.58% with 25.67–30.94% fewer
source extents. With four permitted destination copies per request, total
H2D fell only 4.47–5.31%; a single span saved only 1.36–2.20%. The
four-span plan would issue 1,933–1,952 prefill copies instead of 512.
Only WikiText 192 and 320 passed the combined ≥5% file/H2D requirement
at both caps: **4/16 cells**, not all 16. Decode and fixed payload did
not change. Across 19 positions the dynamic traces touched 287.625–312.75
MiB of the optional 448 MiB bank (cumulative coverage, not simultaneous
VRAM). This is trace pricing, not measured throughput or a new runtime.
Keep the current slot implementation and retain the negative result.

The Mac replay of the full qualification, clocks, three-way history,
partial-slot screen and portable activation probe matched WSL byte for
byte. The crossed GPU kernels ran on WSL only. An independent calculation
from the 24 raw READY/TOKEN streams also reproduced all grouped clock
means and win counts. The frozen clock checkout ran 1,399 Linux tests:
one explicit unrelated Marian custom-op skip (the op was not loaded in
this Mistral environment). Mac regressions with the later descriptive
prefill helper: 1,406 tests, 33 platform skips, plus native CUDA-off checks.
[Evidence fingerprints](evidence/mistral-mc1-quarter.sha256).
