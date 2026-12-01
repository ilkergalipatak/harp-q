# Where does wide dynamic Marian spend time?

Register before collecting phase times. This is a diagnostic, not a new
quality or deployment speed claim. In the qualified teacher clock 850
continuation positions with no optional file read still cost ~1.58× folded
static. The 57 all-GPU positions were too few for the registered comparison.
Do not replace that result by selecting new cases by their hit rate.

On WSL2 GPU 0 only, after the separate Granite clock and its GPU regression:
same trained six decoder fc2 projections, W4 base, one selected W6 band,
wide (2 GPU / 4 inclusive host code slots per layer), per-sentence cold
tags, live GPU KV, batch one, 4 GiB host/no swap. Same sealed WMT teacher
view; two unscored warm-ups (indices 0 and 1). Measure the center-right
row of each block of 16: zero-based 8, 24, …, 248. Use all target
positions; omit the first per sentence only from the continuation totals.
Four fresh non-overlapping workers: ordinary, fenced, fenced, ordinary;
forward, forward, reverse, reverse, with warm-ups in canonical order.
Check GPU identity/idle before each. No new data, tuning, mixed workloads,
or other GPU. No static timing comparison across different studies.

In the diagnostic only, synchronize at the entry to each fc2 projection
and at the end of each contiguous region: (1) energy selection and host
band ID, (2) W4 base linear, (3) obtaining packed codes, (4) unpack,
signed-digit conversion and scaling, (5) residual multiplication and
accumulation. Include a region's ending fence in its host duration; the
entry fence is **not** charged to selection. Within region 3 separately
time actual direct read + authentication, pinned-host staging, and the
blocking H2D upload. These are **nested**, not extra work to sum. Physical
sources must predict exactly which nested calls occur. Retain process and
decoder intervals and the six per-position phase witnesses; they must fit
and never overlap within the synchronized decoder call. The ordinary
control must carry no phase timers. No phase timer is an isolated kernel
measurement or an estimate of physical NAND time.

Before interpreting time, require bit parity of teacher losses and IDs
and equality of bands, source tiers, range digest and bytes to the
already qualified ordinary worker for every warm-up and scored row.
Report both directions' fenced/ordinary mean continuation call ratios
and effect of fences rather than applying a correction. Within each
fenced round give every region's total and fraction of measured fc2 time,
plus fraction of whole call spent in measured fc2. Choose a target only
if the same largest region accounts for ≥30% in both rounds. If the
fenced clock changes mean continuation cost by >25% in either direction
or fc2 is <25% of the whole fenced call in either round, limit any
interpretation to the instrumented projections; it is not a whole-model
bottleneck result. An ambiguous result is valid. Do not speed up Marian
by silently turning its demand-loaded policy into a resident model.

### Result: obtaining packed codes was the largest timed fc2 phase

All four WSL2 GPU 0 workers passed numerical and read-range replay against
the qualified ordinary worker. Each measured the same 959 continuation
calls from 16 WMT24++ sentences (not 3,836 distinct calls). Each read
103,424,000 optional file bytes and uploaded 124,813,312 optional bytes,
including the first position of each scored sentence. Cold tags per
sentence; RTX 4090, batch one, 4 GiB host/no swap. The four host cgroup
peaks ranged from 1.03 to 1.30 GiB; peak Torch allocation reported by
the worker was 352.03 MiB, not total GPU memory.

| Fenced region, six fc2 layers combined | Forward: total ms / % of fc2 | Reverse: total ms / % of fc2 |
| --- | ---: | ---: |
| Select band | 456.0 / 15.72% | 458.7 / 15.70% |
| W4 base | 309.6 / 10.68% | 330.6 / 11.32% |
| Obtain packed codes | 1,014.6 / 34.98% | 1,008.5 / 34.52% |
| Unpack and scale | 805.3 / 27.77% | 805.8 / 27.58% |
| Multiply and add residual | 314.6 / 10.85% | 318.0 / 10.88% |

Within **obtain packed codes**, read plus authentication took 705.9 /
701.9 ms (forward / reverse), host staging 51.3 / 49.5 ms, and upload
165.4 / 164.6 ms. These are included above. The leading region accounted
for about **15% of the whole instrumented decoder call**, not 35% of model
time. The six projections together accounted for 44.07% / 43.94%.
Ordinary → fenced means were 7.304 → 6.862 ms forward and 6.862 → 6.933
ms reverse (0.940× / 1.010×); both instrumentation guards passed.
The target is the existing read-and-authenticate path. This does **not**
identify how much of that time is device I/O vs validation, demonstrate a
speedup, or overturn the folded-static latency advantage.

The Mac replayed the four original manifests and scored records against
the prior ordinary source, reproducing WSL's complete result byte for byte.
WSL suite: 1,134 tests passed. [Replay checksums](evidence/marian-phases.sha256);
worker and audit source `e5c7f9d`.

The [follow-up on actual file misses](MARIAN_FETCH_SPLIT.md) separates
direct read time from the two frame checks with unchanged physical output.
