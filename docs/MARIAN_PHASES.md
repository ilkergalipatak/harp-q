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
