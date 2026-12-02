# BF16-trained W2-first FFNs (development protocol)

Compare on the existing 64 Mistral development windows and sealed Q4_K_M
losses. Keep original W8 attention and shared tensors. Do not open a reserve
or download weights. The previous [truncation controls](MISTRAL_FFN_FLOOR_QUALITY.md)
were PPL 17133.71 W2 / 12.93 W4. Test both endpoints before selecting residuals.

* S: one FP16 scale per group of 128; fit scale AND nearest assignments to
  signed magnitudes (s,3s) using eight weight-only least-squares iterations.
* G: initialize from S, allow the two magnitudes and their dividing threshold
  to move for eight Lloyd iterations; serialize both magnitudes in FP16.
* W4: four child magnitudes per W2 magnitude class; fit the normalized
  low/high four-entry tables separately for each matrix on deterministic
  BF16 weight stripes, never on text. For S/G use the midpoint t and
  high-cell range b−t. Primary T shares the exact G base but gives the
  high class its own original group maximum (one FP16 in the refinement).
  Tables travel inside the framed residual, not hidden side metadata.
* T has real W6 and W8 descendants: each two-bit signed residual stage can
  choose zero or one of three corrections with its serialized FP16 scale.
  Absent optional frames leave the preceding usable prefix. Round all
  serialized scales before fitting descendant codes. No HQRA reader changes.

Run S2, G2, S4, G4, T4, T6 and T8 layer-major on a single RTX 4090. The
quality worker sees only input IDs, sealed packets and the original
attention/shared weights; no original FFN or targets. Audit last 48 target
losses/window, plus both halves. Primary internal gates: G2 beats stock W2
and T4 beats stock W4 (one-sided paired 95% upper NLL <0). External T4
gate: upper relative PPL vs Q4_K_M ≤+1%; W2 is not promoted as usable
unless **it** passes this external margin. Separately report S at matched
framed bytes and T's larger actual bytes; do not equate unequal bitrate.
Do not infer I/O savings or speed from dense quality evaluation.

Before inspecting paired losses, register 16-token prefill + 48 forced
decode steps with a real GPU KV cache: T4 on rows 0 and 32 at both 2 and
4 GiB host envelopes; G2 on both rows at 4 GiB. Count actual framed
projection file bytes separately from 8192 embedding bytes/token.
Compare all suffix NLLs to the corresponding layer-major run: no changed
greedy ID, max absolute NLL difference ≤0.15 and mean ≤0.03. Record
wall times descriptively, not as a randomized speed trial.

Follow-up (after seeing endpoints; same development set). S4's aggregate
weight SSE is only ~3.5% above G4's, yet its language loss collapses.
Test six counterfactuals: in all 32 layers swap just one projection role
(gate, up, or down) from S4 to G4 and reciprocally from G4 to S4. Keep
all other bytes fixed. Report actual FFN bytes and paired loss changes;
these arms isolate a role, not an individual weight or a fitted serving
policy. No extra shards or evaluation split.

Second diagnostic, registered before either counterfactual result: keep
exactly 256 original BF16 weights per matrix (one charged 4 KiB page).
Compare absolute-magnitude top 256 (stable flat-index ties) against the
same count drawn uniformly without replacement at a fixed independent
seed per matrix. Try S4, G2, T4 and T6, no fitting on tokens. Restore
these positions before the projection; no original weights visible to
the scoring worker. Count 96 pages, not just their useful payload.
This is a quality test, not a fused sparse-lane or SSD latency result.

After observing the all-role sparse result, a narrower development
counterfactual keeps the same 256 entries **only** in one projection
role. Compare down, gate and up separately at an identical 32 × 4096
bytes on S4 and T4. The remaining 64 matrices get zero exception bytes.
This distinguishes two complementary explanations without fitting a
threshold or selecting a layer by its observed score.

## Measured endpoints

Mistral-7B-v0.1, both original SHA-pinned shards, 32 layers. RTX 4090
GPU 0, driver 610.88, WSL2 6.6.87.2/ext4, PyTorch 2.7.1+cu126,
Transformers 4.51.3. Offline CUDA build: 12.9.86, GCC 12.4, sm_89. Endpoints
use a dense layer-major quality oracle with no KV cache; max GPU allocator
reservation 7.28 GiB. This is **not** the memory footprint of the demand
reader. PPL below is exp(mean NLL) on the last 48 positions of each of
64 known development windows, not autonomous text generation. Upper
bound is a 10,000-resample one-sided paired 95% window bootstrap.

| FFN representation (attention always W8) | FFN framed GB | PPL | vs external Q4_K_M | Upper bound |
|---|---:|---:|---:|---:|
| S2 (one scale, matched old W2 bytes) | 1.531 | 13766.91 | +114879.08% | +133215.93% |
| G2 (two centroids) | 1.619 | 3969.62 | +33053.66% | +40124.56% |
| S4 (matched old W4 bytes) | 2.974 | 16965.94 | +141596.95% | +174133.50% |
| G4 | 3.062 | 13.35 | +11.48% | +14.28% |
| T4 | 3.150 | 12.98 | +8.40% | +10.86% |
| T6 | 4.681 | 12.19 | +1.81% | +2.77% |
| T8 | 6.212 | 12.03 | +0.47% | +1.13% |

External Q4_K_M is 11.9734; previous stock truncated W2/W4 are
17133.71/12.93195. G2 beats stock W2 on 60 of 64 windows, spending
88,080,384 more framed bytes. T4 costs 176,160,768 more framed bytes
than stock W4 and does not improve it (paired PPL +0.37%, upper +1.87%).
Neither primary passes; even the T8 upper bound misses +1%.
In particular, falling local SSE is not evidence of better language
quality: S4's SSE dropped from 6491.76 to 567.19 vs S2 while PPL rose.

## What actually crossed each tier

Six fresh process scopes, no swap, single stream, batch one, prefill
16 then 48 single-token steps; cached activations/KV stay on GPU. Two
different fixed histories (rows 0 and 32), not autonomous generation.
Only allowed stages are mounted; one signed-off contiguous prefix per
projection. File byte counts below are guest O_DIRECT projection bytes,
not physical NAND counters. Also charge one 8,192-byte embedding row
per decode token. Weight traffic repeats exactly across both histories.

| Native arm | Host limit | Warm file GB/token | Warm H2D GB/token | Mean ms/token (rows 0 / 32) |
|---|---:|---:|---:|---:|
| G2 | 4 GiB | 0 | 1.901 | 173.6 / 198.4 |
| T4 | 4 GiB | 1.300 | 3.398 | 1781.5 / 1758.7 |
| T4 | 2 GiB | 3.084 | 3.398 | 3069.4 / 3062.7 |

Clocks start before the direct embedding read and stop at CPU-visible
logits; 48 post-prefill observations, no extra discarded warm-up.
Different precision is different quality, not a speedup comparison.
All 288 suffix argmaxes matched the **corresponding quantized** dense
reference (six runs × 48), not a BF16 oracle. These observations cover
96 distinct history positions. No additional model files downloaded.

## Why did nominally similar four-bit codecs diverge?

Switching only **down_proj** in all 32 blocks from S4 to G4 brings S4
from PPL 16965.94 to 14.59. Gate-only and up-only substitutions leave
it at 20167.95 and 17863.13. Conversely, starting from G4 (13.35),
switching only down to S4 gives 19742.17, versus 13.70 gate-only and
14.11 up-only. Every single-role swap changes the same number of
matrices and the same number of framed bytes. This is causal for these
counterfactuals, not a claim about every language model.

Keep 256 exact BF16 coordinates per matrix using a separate aligned page:

| Parent | No pages | 96 random pages | 96 top-magnitude pages | Top vs Q4 (upper) |
|---|---:|---:|---:|---:|
| S4 | 16965.94 | 16975.17 | 14.0940 | +17.71% (+22.43%) |
| G2 | 3969.62 | 3970.22 | 3688.4286 | +30705.19% (+37064.51%) |
| T4 | 12.9796 | 12.9794 | 12.7445 | +6.44% (+8.43%) |
| T6 | 12.1904 | 12.1904 | 12.1806 | +1.73% (+2.67%) |

These 96 pages store 24,576 coordinates across 5,637,144,576 FFN
weights, costing 393,216 framed bytes in addition to the chosen parent.
All-role overlay arms above are quality measurements, not native clocks.
For an equal **32-page (128 KiB)** budget:

| Parent | Gate only | Up only | Down only | All 96 pages |
|---|---:|---:|---:|---:|
| S4 | 21594.72 | 19039.87 | **15.3541** | 14.0940 |
| T4 | 12.9661 | 12.9572 | **12.7901** | 12.7445 |

The down-only T4 improvement is −1.46% vs T4 with no pages; it still
costs +6.82% PPL vs external Q4_K_M. The same sparse budget does **not**
fix pure G2. A quantizer should protect influential weights before tuning
packet-selection heuristics; do not mistake near-total recovery from a
pathological comparator for a win over a competitive external engine.

### Prospective sparse native gate

After the role-only quality screen, replay **both** S4-down and T4-down
at 4 GiB on rows 0 and 32, order T0, S32, S0, T32. Use an explicit
direct-read page per down matrix on first demand; keep only 1,536 useful
bytes/page on GPU, debited from the weight slot budget. Compute the
correction from the live packed W4 code and exact exception on GPU.
No dense FFNs, all-role exceptions or reference scores visible. Require
exactly 32 authenticated 4 KiB reads on prefill, zero warm exception
reads, the same top-1/NLL tolerance as above and full GPU KV coverage.
Record clocks, not a randomized head-to-head throughput claim.

The native host cgroup (2/4 GiB) is not a VRAM limit. The PyTorch CUDA
allocator is separately capped at 1,728 MiB; device context/driver
memory can be higher in nvidia-smi. Static norms and output head stay
on GPU; each embedding row is read on demand. No model KV is written
to disk.

The correction is an additional CUDA launch on the same stream as the
packed projection. A thread owning a touched output row visits its
sorted coordinates and adds Σ(exact BF16 − decoded W4) × activation to
that output. It never uploads a dense FFN. O_DIRECT pages carry matrix
and bank identities, ordered coordinates, CRC and a pinned SHA-256;
missing optional data leaves the ordinary contiguous B1 prefix usable,
while corrupted data is rejected. The scored study requires **all** 32
expected pages to be accounted for; a fallback is not scored as success.

**Result:** all four native down-only cells passed: 192/192 suffix
argmaxes matched the patched dense model, max absolute target NLL
difference 0.0000714. Every scope read precisely 131,072 exception
file bytes on prefill, transferred 49,152 exception bytes to GPU and
performed no further exception reads/uploads during decode. Each
scope made 1,568 down corrections (32 × 49 forwards). Separately,
12 real projections (layers 0, 1, 31; S4/T4; 1/3 inputs) agreed with
FP64 dots after NumPy decoding and exact replacement: worst relative
L2 2.07e−7, worst scaled max error 3.23e−7. This shows the sparse
effect can be realized from paid bytes, not just from editing a dense
tensor in a reference model.

| Down-only native at 4 GiB | Warm projection file / H2D (GB/token) | Mean ms (rows 0 / 32) | p95 ms (rows 0 / 32) |
|---|---:|---:|---:|
| S4 + down | 1.102 / 3.222 | 1615.7 / 1586.1 | 1714.9 / 1685.3 |
| T4 + down | 1.300 / 3.398 | 1774.4 / 1775.5 | 1908.5 / 1926.6 |

The remaining mandatory traffic is large. These are descriptive times
for one run per row, not evidence that exceptions accelerate decode or
beat another engine. All raw evidence was replayed on Mac: 501 floating
fields agree to ≤3.64e−12 absolute, all discrete fields exactly.
Mac/WSL Python suites: 1,600 tests each (35/26 explicit skips);
Mac CPU-only CTest: 15 passed, 20 explicit platform skips, no failures.

### Reproduction

Existing source checkout in OUT/src; use the two pinned Mistral shards
that are already on the approved WSL host. Never put weights/banks in Git.
Use `bash scripts/run_w2_first_wsl.sh PHASE ROOT OUT [args...]` with
fresh phase output directories; no network. Run `build` and `kernel`,
then `quality BANK_SHA`; native controls use `native ARM ROW GIB`.
`witness` tests direct packed CUDA dot vs independent FP64 dot after
NumPy decoding (3 real projections × 7 prefixes × token widths 1/3;
max relative L2 2.11e−7). For the follow-ups run `hybrid BANK_SHA`,
`sparse-build`, `sparse BANK_SHA SIDE_SHA`, `split BANK_SHA SIDE_SHA`,
`exception ARM ROW 4` in the registered order, and `exception-witness`.
Native execution and offline scans are distinct scopes. The builder's
early key-mapping rejection produced no packet files; the passing builder
verified all 96 logical names against the checkpoint's `.weight` keys.

Model-free replay on either host:

```bash
PYTHONPATH=src:scripts python scripts/audit_w2_first.py OUT PREVIOUS_FFN_FLOOR MODEL_FREE \
  --native --followup --location --exceptions
```

All-phase archives and binaries: [SHA-256 ledger](evidence/mistral-w2-first.sha256).
OUT contains raw logits/loss sufficient statistics but no bank payload is
needed to audit. Use the local WSL ext4 tree for further operative runs;
Mac is a verifier only.

### Decision for the next study

Keep the reference and the down-only exact-page arm, not the S/G/T
codec as a production default. Further top-k tuning on these 64
reused windows is not confirmation. Next compare weight-only vs
activation-weighted W4 fitting on disjoint calibration inputs with
the same fixed down pages and **identical total framed bytes**;
include stock W4 and Q4_K_M. Freeze windows and budgets before
scoring. Promote only if the one-sided +1% quality gate and the
separate matched two-budget decode gate both pass. Do not infer that
the Mistral result transfers to Marian, Mixtral or Granite.
