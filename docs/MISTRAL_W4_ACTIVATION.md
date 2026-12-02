# Can activation information pay for itself at exactly the same W4 bytes?

Development follow-up to [B1](MISTRAL_W2_FIRST.md), fixed before scoring.
No downloads, publication reserves or new text. Use the original training
fit panel (32 × first 64 input IDs, no targets). Compare with the frozen
64-window development inputs and reject any shared contiguous 16-gram.
Compute uncentered 128-column Gram blocks on the actual inputs to each
of the 96 FFNs of the original BF16-stored, FP32-compute Mistral teacher.
Fit never sees dev; the quality worker never sees BF16 FFNs or training
Grams. Use the same W8 attention, G0 bits, original T child dictionary
and 32 exact down pages. Four W4 variants, all with a single T1 child:

* old: original group maximum for the high-class range.
* uniform: refit the serialized FP16 high-class endpoint by six
  conditional least-squares steps; exclude exact coordinates. Keep the
  best rounded candidate, including old. Zero weight on exact exceptions.
* diag: same search weighted by the input Gram diagonal.
* block (primary): start from diag. Use damped, 128-column inverse-
  Cholesky sequential error feedback to reassign the four child values
  per sign/magnitude class. Exact exceptions have zero final error.
  Select per group among old, uniform, diag and feedback by undamped
  calibration output squared error. This is block-local, not full GPTQ.

Primary: block vs uniform paired one-sided 95% upper NLL <0 **and**
block vs Q4_K_M upper relative PPL ≤+1%, using 64 window-level bootstrap
units / 3,072 suffix targets. Report stock W4 and old T4-down even on
failure. Each arm pays 3,149,922,304 FFN frame bytes plus 131,072 down
exception bytes. No new runtime dictionary, masks or Hessian required.
If quality qualifies, test direct decode at 2/4 GiB against the external
history/clock gate; otherwise do not claim serving superiority. Only
the first two stages of a new candidate are published by this study:
old T6/T8 children must not be appended to a changed parent.

As an integration control irrespective of the quality decision, run the
primary block arm with real KV and direct reads on development row 0
at 4 GiB (16+48); compare with its own batched logits. This single
control is not the joint two-budget speed gate.

After the primary score, diagnose the objective without fitting again.
Forward the original BF16-stored teacher on 32 fit and 64 separately
sealed train-gate windows. For each FFN on those exact original inputs,
measure both block-diagonal output-error predictions and the actual
full projection error (includes cross-group terms), per arm. Compare
within each matrix relative to the same original output. No scoring
targets, held-out publication documents or new codebooks in this pass.

Additional causal diagnostic after the fit/gate probe: freeze the diag
arm and W8 attention. Swap exactly one FFN role across the 32 layers
to original BF16 weights, and reciprocally leave only that role quantized.
Include unchanged diag and all-original FFNs. Charge the hypothetical
BF16 bytes and report all eight arms. These endpoint interventions are
not deployable equal-budget candidates, nor mathematical lower bounds
on language loss. Do not promote a role chosen on this panel.

After seeing the BF16 role intervention, test progressive bytes rather
than storing an original down matrix. Keep diag W4 gate/up unless a
donor is specified; use the previously authenticated original T4/T6/T8
down chain with the same exact down pages. Never splice old T2/T3 onto
the changed diag T1. Score all seven paths: T4/T6/T8 down with no donor;
T6 down with all gate, all up or alternating gate/up by layer at G2;
T8 down with both at G2. Charge actual per-matrix bytes and compare to
the 3,150,053,376-byte envelope; an unfunded quality win is not a matched-
budget or serving win. No new text or hyperparameter search.

Storage follow-up (registered after tier scoring, before timing): test
only the quality-qualified T8-down path, on the same WSL ext4 volume.
At each 2/4 GiB host cap reprice the actual whole-matrix placement and
read **all and only** its nonresident framed projections per warm token.
Use eight readers, existing 2 MiB aligned direct-read harness, SHA-256
before timing, fresh no-swap process, one excluded sweep and five timed
sweeps per process. Two processes per cap, in order 4/2/2/4. No
generation or GPU math. Verify the filename/digest/byte ledger and the
guest I/O charge. Compare storage-only time with the historical row-0
whole-token clocks; neither is a W8 serving measurement.

## Results and decision — WSL2, physical RTX 4090 #0

**Primary result: no equal-byte win over the external control.** The
diagonal fit improves on uniform conditional fitting; the more expensive
block calibration does not. The original down projection is the
highest-leverage role in the interventions below. Higher precision there
recovers development quality but does not solve the transfer problem.

| FFN W4 fit (same 3,150,053,376 framed bytes) | PPL ↓ | Relative PPL vs Q4, one-sided upper 95% |
|---|---:|---:|
| Old T4 + exact down pages | 12.7901 | +8.909% |
| Uniform conditional fit | 12.7629 | +8.606% |
| Diagonal activation fit | 12.6974 | +7.960% |
| Block feedback (primary) | 12.7821 | +8.689% |

Stock HQRA W4: 12.9319; sealed llama.cpp Q4_K_M: **11.9734**.
Block minus uniform: +0.151% relative PPL, upper +0.633%, 30/64
window wins. Diagonal minus uniform: −0.513%, upper −0.184%.
Scores are on 3,072 common suffix targets (64 windows × 48), not five
independent datasets. These are WikiText-2 **train-split development**
windows that this project has used before, not a publication holdout.
The 10,000 paired draws resample windows, not tokens (seed 620476).

**Why did the calibration objective mislead?** Out of 44,040,192
groups, empirical selection chose old/uniform/diagonal/feedback in
383,977 / 1,096,277 / 1,219,541 / 41,340,397 groups. The actual
normalized full-output MSE (mean of 96 per-matrix ratios) fell from
0.0051773 (diagonal) to 0.0046231 (block) on the fit inputs, but only
from 0.0052175 to 0.0051927 on the disjoint gate. Full-output MSE
includes cross-group effects; it is not end-to-end next-token loss.
Most of the fit advantage did not transfer to independent activations,
and the development language ranking actually reversed.

### Role and precision interventions (exploratory)

With W8 attention fixed and diagonal W4 elsewhere, restoring all 32
down projections to the original BF16 gives **11.9817** (Q4 upper
+0.788%); restoring only gate or up gives 12.6197 / 12.7061. The
reciprocal experiments, leaving only down/gate/up quantized, give
12.6345 / 11.9998 / 11.9641; original FFNs give 11.9903.
Restoring down costs 5,872,025,600 FFN bytes in total. This was a
counterfactual to localize a quality problem, not an on-demand BF16 run.

| Gate / up / down deployment precision | FFN framed bytes including pages | PPL ↓ | Q4 upper 95% |
|---|---:|---:|---:|
| W4 / W4 / T4 | 3,150,053,376 | 12.7028 | +7.954% |
| W4 / W4 / T6 | 3,653,369,856 | 12.0911 | +1.871% |
| W4 / W4 / T8 | 4,156,686,336 | **12.0001** | **+0.931%** |
| W2 / W4 / T6 | 3,139,567,616 | 14.7988 | +27.809% |
| W4 / W2 / T6 | 3,139,567,616 | 14.0428 | +19.761% |
| Alternating W2 donor by layer / T6 down | 3,139,567,616 | 14.0492 | +20.768% |
| W2 / W2 / T8 | 3,129,081,856 | 16.8733 | +47.543% |

T4/T6/T8 use the authentic old down chain; gate/up W4 use the new
diagonal child. All prices are FFN frames, **not VRAM or whole-model
sizes**. T8's mean gap vs Q4 is +0.223%, but it costs an extra **960
MiB**. T6 costs +480 MiB: its mean +0.983% looks within margin while
its upper bound fails. The Q4 comparison is against a historically
sealed control on the same inputs, not a new time-interleaved run.

### Timing and data movement

* The equal-byte primary **W4** run actually used a GPU KV cache,
  batch one, 16-token prefill and 48 teacher-forced single-token
  forwards. All 48 greedy predictions agreed with its own quantized
  batch reference; maximum absolute target NLL error was 0.0000115.
  The down pages required 131,072 guest-file bytes and 49,152 H2D bytes
  on first use, zero additional page bytes afterwards. At 4 GiB the
  warm projection path read 1,300,234,240 bytes and sent 3,398,303,744
  bytes H2D per step, excluding the 8,192-byte embedding row. The last
  46 steps averaged 1,780.86 ms (p95 1,909.28); reserved GPU peak
  1,686,110,208 B, cgroup host peak 3,422,375,936 B. No model was
  fully installed in VRAM. The historical external mean is 58.16 ms.
* For the **W8-down** quality path, ideal byte-granular placement within
  these pools still needs **4,395,941,888 B H2D per dense token**.
  With the observed PCIe 4.0 ×16 link at 16 GT/s and 128/130 coding,
  that is at least **139.52 ms** even with no protocol or compute cost.
  The ideal minimum guest payload at 4 GiB is 2,256,846,848 B; the
  actual whole-matrix allocator schedules 2,306,867,200 framed bytes.
  At 2 GiB it schedules 4,090,494,976 B. These are arithmetic on the
  sealed layout, not W8 decode timings. See the [original hardware and
  comparator study](MISTRAL_EXTERNAL_HISTORY_CLOCK.md) for the PCIe and
  same-history clock evidence. This bound does not apply to shifted
  compute, a different device weight allowance or sparse MoE.

The storage-only follow-up read the files above with `O_DIRECT` on
ext4. Each entry pools ten timed sweeps across two new clients, with an
additional excluded warm-up in each client. SHA-256 matched every file
before timing; bytes charged by the guest equaled requests in all 24 sweeps.

| Host cap | Stage files / read calls per sweep | Guest bytes/sweep | Mean / p95 ms | Historical Q4 whole-token mean, row 0 |
|---|---:|---:|---:|---:|
| 4 GiB | 144 / 1,160 | 2,306,867,200 | 309.82 / 310.36 | 58.16 ms |
| 2 GiB | 252 / 2,078 | 4,090,494,976 | 550.95 / 552.80 | 911.07 ms |

At 4 GiB even the fastest observed isolated read (309.61 ms) was over
five times the historical external whole-token mean. At 2 GiB storage
alone **does not** rule out matching that comparator. These are fixed-set
guest-visible reads, not SSD-controller traffic or a fundamental maximum
for the device; do not add this time to the PCIe lower bound as if they
could never overlap. W8 has not been run as native end-to-end decode.

**Decision.** Keep W8-down as a quality reference, not a published win.
Do not continue tuning group fit against this same development panel.
Next screen the dense working set *before* scoring another quantizer:
at the measured 4 GiB read rate (7.45 GB/s), the previous 58.16 ms buys
about **433 MB** of direct reads even ignoring compute. This is a
screening target, not a device limit. A candidate must change bytes
or their place of computation: e.g., keep a compact mandatory down
base close to compute, request only calibrated high-influence channel
groups, and pair it with a budgeted nonresident gate/up path. Charge
fallback pages, routing work, host activation transfers and frame padding.
Compare first to dense W8-down at matched text and honest cache budgets;
qualify against Q4_K_M at both caps before opening the reserve or using
the conditional cross-family promotion. Do not interpret this dense
result as a failure of selected-expert MoE streaming.

### Reproduction

GPU workers: physical RTX 4090 #0 only, WSL2 Linux 6.6.87.2, guest ext4,
NVIDIA 610.88, CUDA build 12.9.86 / sm_89 / GCC 12, PyTorch 2.7.1+cu126,
Transformers 4.51.3, Mistral-7B-v0.1 (the two pre-existing pinned shards).
The fit and gate are 32 × 64 and 64 × 64 teacher-input tokens. The
auditor rejects overlapping corpus offsets and cross-panel 16-grams.
Scoring used frozen inputs without next-token labels in the GPU workers.
Fresh worker cgroups have no swap; no publication data or new download.

Use an empty study directory on the other machine, with this source at
`STUDY/src` and the named donors already provisioned (see the WSL
wrapper for paths). Run `bash scripts/run_w4_activation_wsl.sh PHASE ROOT STUDY`
in order: `kernel`, `gram`, `fit`, `score` (extra argument: fitted
manifest SHA), `native` (extra arguments: `0 4`), `probe`, `roles`,
`tiers`, then `storage-a` through `storage-d`. Use the exact fit
toolchain: a different binary requires qualification, not bypassing
the known identity. For a model-free independent replay:

```sh
PYTHONPATH="$SRC/src:$SRC/scripts" "$PY" "$SRC/scripts/audit_w4_activation.py" \
  "$RAW" "$FFN_FLOOR" "$B1" "$EXTERNAL" --roles --tiers
PYTHONPATH="$SRC/src:$SRC/scripts" "$PY" "$SRC/scripts/read_w4_tier_sweep.py" \
  "$EXTERNAL/model-free/manifest.json" "$B1/bank/manifest.json" "$RAW/fit/manifest.json" "$RAW"
```

Only [SHA-256 receipts](evidence/mistral-w4-activation.sha256), code
and summaries are in Git. The private raw archives contain scores,
metadata and I/O witnesses, not weights. The 519 scalar fields in the
quality/traffic audit agree on Mac and WSL (maximum absolute numeric
difference 3.56e−15); JSON byte identity is not claimed across platforms.
The separate storage replay was byte-identical. Python: 1,607 tests
on both hosts, 35 explicit platform skips on Mac / 26 on WSL, zero
failures. Mac native CTest with CUDA OFF: 15 passes, 20 explicit skips.
