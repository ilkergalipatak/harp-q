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
