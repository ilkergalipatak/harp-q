# What can a wider physical Mistral test establish against Q4_K_M?

Prospective registration, before selecting the rows or reading their
paired scores. Do not search seeds, substitute a panel, fit a policy or
silently complete a more favorable subset. Same trained Mistral-7B,
existing WikiText and Shakespeare 512 × 65 ID panels, frozen llama.cpp
Q4_K_M records and [qualified physical 16+48 scorer](MISTRAL_LAYER_REPLAY.md).
These are **new physical measurements on existing texts**, not unseen
corpora or another external execution.

1. For each source independently take two rows per contiguous 16-row
   stratum (32 strata). Exclude the five studied physical IDs
   0, 64, 192, 320, 448. Rank eligible indices by ascending SHA-256 of
   ASCII `harpq-quality-cohort-v1:{key}:{i}`, key `wiki` or `play`,
   unpadded decimal index, breaking ties by index. Keep the first two in
   that order. Abort on duplicate 64-input histories across selected
   cases or collision with a prior physical input, not redraw.
2. Full design: 64 histories × 64 targets per source at **each** of
   2 and 4 GiB host/no swap. GPU 0 only; same layer-local arena,
   queue, KV, threads and no original weights or comparator scores in the
   worker. For every history check input IDs, predicted IDs, KV, 224
   first disk acquisitions, 10,752 GPU hits and every selected queue,
   allocation limits and original cap-specific bindings. Demand exact
   cross-cap full score bits and ranked pages; compare physical NLL to
   archived dense HARP to within 0.0001 nat/token on **every** row.
3. Primary full-cohort endpoint: physical minus Q4_K_M mean NLL on the
   same targets; transform with `100 * expm1(delta)` to % relative PPL.
   Report by source and cap, no pooled rescue. Resample the **32 whole
   two-window strata** with replacement (10,000 draws, NumPy default_rng
   seed 620433, one-sided 95th percentile, same draws for all arms).
   Upper bound ≤ log(1.01) in each source and cap, in addition to
   fidelity and traffic gates. Not 4,096 independent tokens; this
   empirical interval is not a distribution-free population guarantee.
4. Before the GPU run, compute this exact statistic on the **archived
   dense HARP** in place of physical, on the fixed 64 rows. If all
   row-loss errors obey the fidelity gate, every bootstrap mean shifts
   by at most 0.0001 and so does its quantile. Report the lower/upper
   feasible endpoint. If the **lower** endpoint exceeds the margin for
   either source, the complete registered *joint* test cannot succeed:
   do not run the full expansion. Passing this mathematical feasibility
   check is not passing physical quality. Do not select a different seed
   if it fails.
5. Run a bounded verification in either case: the **first** ranked row
   of strata 0, 8, 16, 24 per source, both budgets, with source and
   budget order reversed in odd quartiles. This checks that the
   physical mechanism works on previously unstreamed rows, including a
   direct Q4 loss comparison; **no interval or success claim on four
   rows per source**. Preserve failures and stop the expansion on a
   failed gate. No automatic full run even on success.

Per sealed history: 8,872,001,536 file payload B / 8,758,231,040 H2D B.
The first 16 scopes budget **141,952,024,576 / 140,131,696,640 B**;
all 256 scopes including the first slice would request
**2,271,232,393,216 / 2,242,107,146,240 B**. These are planned charges
for scored weights/embedding, not physical NAND or total I/O. No
generation latency, unseen-data generalization or total-client VRAM
decision in this study.

Secondary receipt check, before inspecting the physical loss results:
rehash the full stored llama.cpp score parent and placement log for
each of the eight selected rows, bind its original 65 IDs and export
only its 64 × 32,000 scores. Independently recompute the 64 shifted
target losses for each arm and reproduce the primary row means.
Descriptively report token wins/ties/losses, top-1 agreement and the
fraction of gross **positive** excess loss contributed by the worst
five positions, separately by source. Count each paired history once
if cross-cap equivalence holds. No removal of difficult positions and
no new quality threshold, model execution or latency claim. Archive
I/O for this check is separate from the scored worker traffic.

Mechanism contrast (secondary, frozen before reading pilot losses): on
the same 64 registered rows, compare archived dynamic eight-page bands
with calibrated **fixed eight-page bands** (`staticmicro`, same 59 × 8
pages per layer/position). Report the paired mean PPL change and
one-sided 95% upper bound using the same strata/draws, and the conditional
upper endpoint if every physical/dense drift is ≤0.0001. Reference is
zero change, not the +1% external margin. On the four physically scored
rows/source, report physical-vs-archived-static mean and window wins,
descriptive only. No new *physical static* execution, timing or actual
static traffic in this contrast. Even a benefit from adaptive selection
cannot rescue the registered Q4_K_M gate.

## Decision: stop this expansion; keep the physical mechanism

The preregistered draw (`16e0ee1`) and outcome-blind identities
reproduced byte-for-byte on WSL and Mac. Each row's 64 inputs had a
distinct digest, including against the five previous rows per source.
The original dense quality receipts give the following for the locked
64 windows/source. Lower PPL is better. The range is for the *upper
endpoint* if the registered physical fidelity requirement holds on all
64; it is **not** an observed physical confidence interval.

| Source | Dense vs Q4_K_M point | One-sided dense upper | Feasible physical upper vs +1% | Decision |
| --- | ---: | ---: | ---: | --- |
| WikiText | −0.360% | +0.813% | [+0.803%, +0.823%] | Compatible, not physically confirmed |
| Shakespeare | +0.065% | +1.177% | [+1.167%, +1.187%] | Incompatible with joint fidelity and +1% margin |

The Shakespeare point is near zero: this is not proof of a >1%
population penalty. It *does* rule out joint success on this exact
design: if physical drift exceeds tolerance fidelity fails; if it stays
inside, the upper endpoint fails. **Do not spend the remaining
2,129,280,368,640 logical file bytes or replace the draw.**

### Actual 16-scope first slice

WSL2/ext4, one RTX 4090 (GPU 0, driver 610.88), batch one, known
16+48 history, zero swap, OMP/MKL=8, OpenBLAS=1; one cold worker per
row and cap, no warm-up or timing endpoint. WikiText rows 1, 130, 267,
389 and Shakespeare rows 2, 142, 257, 391: **four windows and 256
targets per source**, not eight independent texts per source. All
16 scopes passed accounting and fidelity. All 16,384,000 score values
and 16,384 ranked page lists matched **between caps** on the eight
histories; this is not an independent token-by-token online replication
on those new rows. Total guest file/H2D bytes: **141,952,024,576 /
140,131,696,640**. Host peaks 1,616,289,792–1,652,289,536 B; Torch
peak reservation 843,055,104 B, not total GPU-client VRAM.

| Source | Physical mean NLL | Q4_K_M mean NLL | Physical / Q4 relative PPL change | Max per-row physical/dense NLL drift |
| --- | ---: | ---: | ---: | ---: |
| WikiText | 2.794734 | 2.748416 | **+4.741%** | 0.00004929 |
| Shakespeare | 3.171599 | 3.175413 | **−0.381%** | 0.00003036 |

Both caps produced the same result. These are four-row point estimates,
not a confidence interval, and their directions differ from the earlier
[sentinel quartet](MISTRAL_PHYSICAL_SENTINELS.md). No single quartet
establishes superiority or noninferiority.

### Same targets and same page count are different checks

The external score export authenticated all eight llama.cpp parents
(2,097,152,000 B total) and their placement logs; 65,536,000 B of row
scores were sufficient for independent Mac replay. No new external
forward or model download. Against Q4 on WikiText the physical policy
had lower / equal / higher target loss on 110 / 0 / 146 positions;
237/256 top-1 choices agreed. The five largest increases account for
37.90% of the **gross increases**, without dropping any observations.
On Shakespeare: 124 / 0 / 132, 214/256 top-1 matches, five largest
24.18%. A top-1 match does not imply the same probability for the
actual target.

Against archived equal-budget **fixed** eight-page bands, physical
dynamic PPL was **0.391% lower on WikiText** (2/4 window wins) and
**1.511% lower on Shakespeare** (3/4), at either cap. On the registered
64 rows, archived dynamic/fixed point changes were −1.750% / −2.072%;
the physical upper endpoint *conditional on fidelity* was
[−1.165%, −1.146%] / [−1.547%, −1.527%]. These are not measured
physical static timings, and do not change the external decision.
Next discriminating systems test: run the fixed-band policy on the same
physical path, allowing its known recurring pages to remain in memory;
compare quality and actual I/O rather than assuming equal byte traffic
from equal arithmetic precision.

### Reproduction and verification

Use the [previous launcher](MISTRAL_LAYER_REPLAY.md) with a new private
study and `--layer-replay --quality-first-slice EIGHT_RESULT`. The
supervisor rechecks the GPU/host configuration and never exposes the
external losses or the last target to model execution. From a checkout
with `PYTHONPATH=src:scripts`, `ROOT` the confirmation tree and
`STUDY` its `quality-slice-v1`:

```sh
python scripts/freeze_physical_cohort.py "$ROOT" "$LANG_STUDY" "$ANCHOR"
python scripts/audit_physical_cohort.py "$ROOT" "$STUDY" "$LEDGER_SHA"
python scripts/physical_cohort_raw_q4.py "$ROOT" "$STUDY" "$PRIMARY_SHA" --portable-pin "$ROWS_SHA"
python scripts/audit_cohort_selection_gain.py "$ROOT" "$STUDY" "$LANG_STUDY" "$ANCHOR" "$PRIMARY_SHA"
```

Omit `--portable-pin` only to export from the original raw external
files into a **new** `q4-rows` directory. Worker `9f9721f`, core audit
`32daa48`, raw verification `c5593c4`, fixed-band contrast `a83a6dc`.
Mac reproduced every decision, count, score identity and byte receipt.
The unrounded reports are **not** identical: eight derived primary
scalars differ by at most 1.11e−14, one secondary mean by 6.94e−18,
two mechanism bound endpoints by 2.23e−16. Raw scores were unchanged.
WSL: all 1,158 tests passed; Mac: 1,158 cases, 30 explicit platform
skips, 13 native CTests executed and 20 platform skips. [Checksums](evidence/mistral-physical-cohort.sha256).
