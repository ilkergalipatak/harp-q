# Mistral: what can we afford to read for the up projections?

**Keep the incumbent.** Quantizing every FFN up projection to Q2_K instead
of Q4_K saved 420 MiB, but raised perplexity by 4.13% in a fresh, controlled
full-model test. Keeping them all at Q4_K helps HARP-Q quality but cannot
match the observed warm guest-read budgets under the current placement.
These are two different experiments, not points on a measured latency curve.
Neither changes the served graph or the progressive packet format.

## New Windows / WSL2 RTX 4090 quality experiment

Used only the resident Mistral-7B-v0.1 F16 GGUF and pinned llama.cpp b6000
toolchain. Quantized from F16, not from a lossy file:

```sh
llama-quantize --tensor-type 'ffn_up=q2_k' mistral-f16.gguf up-q2.gguf Q4_K_M 8
```

Compared GGUF metadata, names, shapes, types, sizes and individual raw
tensor hashes with the original Q4_K_M. Of 291 tensors, **259 are byte
identical**. Only the 32 `blk.*.ffn_up.weight` tensors change: each
33,030,144 → 19,267,584 B. These are 4.5 and 2.625 effective bits per
weight, including block parameters. No new checkpoint or corpus.

Physical GPU 0 only, driver 610.88, WSL2 6.6.87.2, ext4 VHD. Two
separate 4 GiB no-swap host scopes, idle GPU admission, no OOM. The
same resident `control MODEL 33 quality64` executed both models with
33/33 GPU layers; context allocation 256, batch/microbatch 128. CUDA
model-buffer reports were 4,095.05 and 3,675.05 MiB respectively; these
are not total VRAM peaks. This is a conventional fully offloaded **quality
control**, not HARP-Q just-in-time serving or an SSD test.

Both label-free workers saw exactly the 32 × 64 input IDs of the existing
fit panel. Separately score the final 48 predictions of each window with
the 65th ID available to the evaluator. Both full FP32 output files had
262,144,000 bytes. FP64 log-sum-exp, plus an independent log-add-exp check
of eight positions per arm. One-sided 95% paired bootstrap of **windows**,
10,000 resamples, seed 620476. Required upper bound and both half-panel
differences ≤+1% vs external Q4; this is calibration, not a blind test.

| Same 1,536 next-token targets | PPL ↓ | vs external Q4 | One-sided upper | First / second half |
|---|---:|---:|---:|---:|
| External Q4_K_M, fresh | 10.56757 | reference | — | — |
| Same graph, only up is Q2_K, fresh | 11.00404 | +4.130% | +5.806% | +3.517% / +4.747% |
| Unchanged HARP-Q, archived on identical inputs | 11.18817 | +5.873% | +8.701% | +6.965% / +4.791% |

Q2-up improved on only 4/32 windows. Its top-1 choice matched Q4 on
1,351/1,536 tokens; correct predictions were 785 vs 792. The aggregate
probability assigned to the true tokens deteriorated more clearly than
the correct-count comparison suggests. Only the first two rows isolate
the effect of the up codec. The third changes other roles and arithmetic.

## Does the higher-quality up endpoint solve HARP-Q's problem?

Separate reanalysis on **development A**, 64 × 48 = 3,072 targets.
Requalified both endpoints of the archived [FFN factorial](MISTRAL_GGUF_BACKEND_CONTROL.md).
Keep HARP auxiliary/attention/gate/down, but supply **all** up weights at
native Q4_K quality (arm 101); HARP down still reranks on actual
activations. PPL is 11.70898 vs 12.02804 stock HARP-Q (−2.653%;
upper −1.719%). Against external Q4_K_M at 11.68322, the point difference
is just +0.220%, **but upper +1.067% misses +1%**. Against matched-backend
Q4 at 11.66360: +0.389%, upper +1.235%. No change to the margin, no
confirmation panel, no latency run. Do not compare absolute PPL across panels.

## Compact-byte conservation check

One dense warm token under the *existing* all-attention GPU placement and
unchanged HARP gate/down layout/purchases (60 down W4, of which 12 get
one more stage). The checked plans give GPU attention 1,027,604,480 B;
no free GPU FFN pool. Grant **every byte** of the historical occupied
parent RAM pool, optional frame cache *and index* to perfectly placed
compact FFN weights; no other persistent weight copy across tokens.
Allow arbitrary sub-tensor splits and free placement foresight. Ignore
alignment, frame overhead, embeddings, metadata reads and KV. Then:

```text
min guest B/token = max(0, up bodies + gate parents + down parents
                           + demanded down residual payloads − granted resident bytes)
gate = 32 × 32,116,224; down parents = 32 × 16,515,072
down residuals = 32 × (60+12) × 139,264
```

Compare this necessary condition with *measured incumbent guest process
read bytes*, not physical NAND reads. MB in this table is decimal.

| Host cap / archived history | Warm tokens | Stock mean MB/token | All-Q4-up floor MB/token | Affordable up ceiling (bits/weight) |
|---|---:|---:|---:|---:|
| 2 GiB / A row 0 | 6 | 1,969.31 | 2,307.45 | 3.060 |
| 4 GiB / C row 16 | 48 | 225.03 | 592.56 | 2.935 |
| 4 GiB / C row 48 | 48 | 201.43 | 592.56 | 2.835 |

The tightest history permits at most 665,843,029 up bytes on average.
All-Q4 needs 1,056,964,608 B; all-Q2 needs 616,562,688 B. In a static
Q2/Q4 mixture that is room for **at most three** entire Q4 up matrices
over the Q2 base, *before* charging other overhead. Passing this floor
does not predict actual reads or latency. Different GPU/host residency,
cross-token batching, changing down purchases or another encoding requires
a new bound.

## Decision and reproduction

Do not benchmark either uniform replacement as a deployable candidate.
For a quality follow-up, first test whether activation-weighted **Q2_K**
can improve the cheap conventional control at the same packed size. WSL
already has the [32 up-projection Gram records](MISTRAL_V4_GRAM_UP.md);
that previous study changed the HARP vector codec, not this Q2_K control.
Those records were fit on this entire calibration panel: use their
diagonals only with a **different** scoring panel and matched external
control. Freeze before scoring. Only a credible control merits a
progressive implementation with its dependent residuals rebound and
revalidated. Require full-graph external noninferiority before paired
live memory/I/O/decode clocks.
The independent [exact host placement](MISTRAL_EXACT_UP_HOST.md) path
is a systems experiment, not a substitute for better probability estimates.
No family promotion on these data.

Raw WSL records: `mistral-refinement-regret-v1/up-q2-native.jlM69l/`.
[Raw file identities](evidence/mistral-up-envelope.sha256) and
[model-free per-window scores](evidence/mistral-q2-up-calibration.json);
the last ledger entry is the local compact receipt. Keep GGUF and raw
logits private. Replay the paired statistics, matching HARP baseline,
factorial endpoints and byte bounds from the evidence archive:

```sh
PYTHONPATH=src python scripts/audit_up_envelope.py build
```
