# Mistral: comparing three disk layouts at the same precision

Question: if two readers produce the **same** sequence of Mistral weights,
how much work is saved by putting each residual stage in a separately
addressable record? A whole-group reader and a reader compiled for just
two precision endpoints are deliberately different controls. Here “low”
means the frozen 217-of-448 gate/up allocation, not that the whole model
is W4. All three use the same other weights. This tests weight delivery,
not a different quantizer or the entire original four-stage design. The
reader really acquires weights on demand, but in **this** trace the
budget changes are scripted and the group mask is fixed. It does not
show that an online policy predicts an individual token's needs.

Pre-result protocols: [physical arms](MISTRAL_MIDDLE_PHYSICAL.md),
[two-endpoint control](MISTRAL_MIDDLE_SEEKABLE.md), and
[causal language crossover](MISTRAL_MIDDLE_HISTORY.md). The protocols
remain byte-identical to their archived copies. No new model or corpus.

## Storage, not timing

Each bank has its own authenticated index, read on each forward. Flat
stores 448 whole high records plus the single affordable low duplicate.
The two-endpoint control stores a whole record for the 217 groups that
never switch; the remaining 231 have a contiguous low record plus an
upgrade. HARP addresses the individual stages. Packing used no free
copies or links to another bank's payloads. Shared common weights, lane
metadata and policy are not charged three times on disk.

| Gate/up bank | Logical file bytes incl. index | Allocated file bytes on ext4 | Index bytes |
|---|---:|---:|---:|
| HARP individual stages | 1,780,891,648 | 1,780,899,840 | 73,728 |
| Flat independent whole groups | 1,779,322,880 | 1,779,326,976 | 32,768 |
| Fixed two-endpoint control | 1,779,367,936 | 1,779,372,032 | 45,056 |

The registered ceiling was **logical** bytes: interpreting that exact
number as an allocated-block cap would put HARP 8,192 B over it. At a
shared ceiling of 1,780,899,840 allocated bytes, even granting flat zero
filesystem overhead buys no better extra view than group 154. Allocated
bytes here are the files' `st_blocks × 512`, not total VHDX footprint.

Serving setup: Mistral-7B-v0.1, WSL2/ext4, physical RTX 4090 GPU 0,
driver 610.88, PyTorch 2.7.1+cu126, deterministic FP32 (TF32 off).
Batch one, development row 0, a 16-token prefill and eight teacher-forced
decode calls with persistent GPU KV. Independent processes, no warm-up
or timing estimator; first use is charged. The process limits were
4 GiB host/no swap and 4 GiB PyTorch GPU reservation allowance. Common
caches held 1,073,479,680 GPU bytes and 400,490,496 RAM bytes. The
additional 210 MiB gate/up cache fills on call 3 (zero-based) and is
released before call 7. Reads are successful guest file `O_DIRECT`
bytes; they are neither raw NAND traffic nor an estimate of latency.

## First two physical requests

| Across the nine calls | HARP stages | Flat whole-group control |
|---|---:|---:|
| Gate/up + index read (B) | 14,172,344,320 | 15,364,505,600 |
| All weight reads incl. shared 6,851,395,584 B | **21,023,739,904** | **22,215,901,184** |
| Gate/up read calls incl. indexes | 8,262 | 3,900 |
| Paid GPU cache hits | 672 stages | 141 groups |
| Guest process `/proc/self/io` read bytes | 21,368,070,144 | 22,216,245,248 |
| Peak PyTorch reserved GPU bytes | 2,283,798,528 | 2,199,912,448 |
| Peak host cgroup bytes | 2,126,241,792 | 1,768,796,160 |

HARP saved **1,192,161,280 weight bytes (5.366%)** and made more than
twice as many gate/up read calls. The broader guest process counter,
which is not specific to weight files, fell **3.818%** in this pair.
Neither result measures the host SSD's device traffic. Shared startup
reads before the first forward were identical (182,312,960 B) and are
separate in all arms. The kernel read the full common weights required
by the live graph; no modeled common denominator was added.

The independent auditor reconstructed every gate/up extent and hit in
order, checked cache exit at zero, and found 128 matching full FP32
matrix hashes (two regimes × two projections × 32 layers), 576 matching
projection output hashes, and identical vocabulary scores, top token,
observed-target loss and KV content across all nine calls. Those 576
projection outputs are **not** 576 independent tokens. The nine losses
matched the independent layer-major graph within 2.79e−6 absolute NLL.

To verify this pair, check the [physical ledger](evidence/mistral-middle-physical.sha256)
from `middle-live.0ta7Ba`. In its `physical.bkW0Fq` child, with the study
environment from the launcher:

```sh
sha256sum -c --quiet live-pins.sha256
mapfile -t pins < <(cut -d' ' -f1 live-pins.sha256)
"$py" audit_middle_physical.py "${pins[@]}" | cmp - report.json
```

The receipts include allocated-block counts; on another filesystem,
recheck frame and index identities and record new allocation receipts,
not a copy of the old host's physical evidence. Launch scripts use a
fresh output directory and refuse to overwrite a sealed run.

## Stronger test: the fixed two-endpoint reader

The fixed reader required **21,049,212,928** weight bytes: 14,197,817,344
gate/up and index plus the same 6,851,395,584 common bytes. HARP saved
**25,473,024 B (0.1210%)**, not 5%, with identical results for the same
128 matrices, 576 projection outputs and nine score/KV comparisons. The
stronger control removed **97.86%** of the original whole-record gap.
It also took slightly less disk space than HARP. Its own optimized 47
whole-group slots use 219,807,744 B; using the original flat cohort would
instead bill 21,050,871,808 B (calculated, not a fourth GPU run).

| Gate/up bytes per forward, excluding common | HARP stages | Fixed two-endpoint |
|---|---:|---:|
| Low (5 calls) | 1,542,426,624 | 1,540,902,912 |
| High, fill cache (1) | 1,780,891,648 | 1,779,367,936 |
| High, reuse cache (3) | 1,559,773,184 | 1,571,311,616 |

On the three warm calls HARP saved 11,538,432 B each. On the other six
it read 1,523,712 B more per call. This is a small benefit from **what
is retained**, not evidence that only HARP can skip unneeded weights.
HARP also needed **8,262** successful indexed reads versus **4,683**
for this control. Its host and GPU peaks were higher under the same
limits: fixed reader 1,772,711,936 host bytes / 2,233,466,880 reserved
GPU bytes. On the broader guest process counter the sign actually reverses:
**21,368,070,144 vs 21,049,212,928 B** (HARP **+1.515%** in this one
pair). The extra process traffic is not causally attributed. Neither
counter measures host disk bytes; no claim of faster decode follows.

The [two-endpoint ledger](evidence/mistral-middle-seekable.sha256) is
also relative to `middle-live.0ta7Ba`. In `physical.bkW0Fq`, check
`seek-live-pins.sha256`, then replay `audit_middle_seekable.py` with
those two digests, in listed order, and compare to `seek-report.json`.

## Does earlier low precision cause a later language-quality penalty?

Four separate GPU 0 processes ran the complete 32-layer model on the
same 64 development histories (576 next-token targets per policy). L is
the 217-group table; H is the high **hybrid**, not native Q4_K_M. The
three letters apply to positions 0–17, 18–21 and 22–23, respectively.
Language was scored layer-major, not timed. The last column is the
**calculated** incremental-request cost on the registered cache schedule;
only LHL was physically served in the three-reader study above.

| Precision schedule | PPL ↓ | Relative to native Q4_K_M | One-sided 95% upper | Weight bytes for the schedule |
|---|---:|---:|---:|---:|
| Native Q4_K_M (reference) | 19.28420 | — | — | — |
| HHH | 19.45175 | +0.869% | +1.963% | 22,216,065,024 |
| HHL | 19.42064 | +0.708% | +1.956% | 21,739,134,976 |
| LHH | 19.32852 | +0.230% | +1.827% | 21,500,669,952 |
| LHL | 19.30601 | +0.113% | +1.780% | 21,023,739,904 |

No policy meets the registered external +1% upper bound. LHL reproduced
all 576 saved target losses bitwise; HHH matched independently evaluated
high weights within 4.77e−5 maximum target NLL. A change to future
precision left all seven earlier target losses unchanged in both pairs.

The mean LHL−external log loss is the sum of the following paired terms.
Intervals are descriptive two-sided 95% bootstrap intervals over the
64 whole histories, not over 576 independent tokens (10,000 resamples,
seed 620741, no multiplicity correction).

| Additive mean NLL contribution | Estimate | 95% interval |
|---|---:|---:|
| High hybrid minus external Q4_K_M | +0.008651 | [−0.003876, +0.021502] |
| Low early positions instead of high | −0.006355 | [−0.019439, +0.006179] |
| Low late positions instead of high | −0.001601 | [−0.006128, +0.002756] |
| Early × late interaction | +0.000435 | [−0.001415, +0.002291] |

When all current weights had already returned to high (positions 18–21),
the inherited early difference was −0.007847 NLL [−0.029275, +0.014797].
At position 22 the immediate effect of switching low was −0.005379 after
a high prefix and −0.000619 after a low prefix; their difference was
+0.004760 [−0.006408, +0.016199]. No directional carry-over or damage
from the late switch is established. On point estimates the low schedule
**offset**, rather than amplified, part of the high endpoint's difference.
This does not imply that lower precision is generally better, nor does
a near-zero mean establish equivalence. Full position-23 estimates and
half-panel quality gates are in the audited report.

The [history ledger](evidence/mistral-middle-history.sha256) is relative
to `gate-transport.wJ5azr`. In `middle-history.LZnvQJ`, verify
`language-pins.sha256`, then run `audit_middle_history.py` with those
four digests in order and compare to `report.json`. No model weights,
token IDs, score arrays or raw traces are in this repository.

**Decision:** keep the JIT implementation and the two-endpoint reader as
its minimum fair baseline. Stop optimizing this one fixed table on the
same nine-call pattern. Before a latency or cross-family claim, freeze
a different test of **unannounced** memory changes on unseen traces,
offer the control the same information, precision choices and budgets,
and charge its cache fills and the selector's own work. Screen a better
high endpoint against native Q4_K_M on independent inputs before opening
a publication-quality panel. No new download or architecture promotion.

Follow-up: [unannounced cache leases](MISTRAL_ONLINE_LEASE_RESULTS.md)
prices every ten-call order at 0/105/210 MiB against the strong reader.
The ceiling applies to this specific pair of cache policies and the two
reachable group endpoints, not to all progressive quantization.
