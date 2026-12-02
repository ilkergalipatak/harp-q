# Fit a small offline codec map against causal loss, not weight SSE

Registered before seeing the single-layer/eight-layer intervention
scores or fitting any mask. This is a **different** experiment from the
A-only explanatory layer study. No A-based selection or panel E. Keep
the cheap runtime (20;60,12,0) per-token route. Fixed already available
V4 and two-state encodings; change no weights or maps during scoring.

Use the distinct old 32-window WikiText train fit panel (hash
`33e0fc0d51f295a14e7fed601714ff719c3c2e9fbb2256dac12b553fea59af6d`).
The offline scorer sees only 64 input IDs per history. Score one all-V4
control and eight predeclared interventions: change just up or just down in
one contiguous eight-layer block to trellis. External offline fit uses
48 suffix targets/window, and measures paired mean NLL minus control.
Set a block/role bit only if **both** 16-window half means are negative
and the pooled mean plus one sample standard error is strictly negative.
No gain cutoffs, mask search, second pass, or respecification. Empty mask
means stop. Report every comparison and the bit field. This is a fitting
heuristic, not eight significance tests or a claim of additive effects.

If nonempty, combine *all* selected bits exactly once on A. Compare to the
same V4 control, the exploratory up-only codec, and Q4_K_M. Primary internal
gate: ≥1% lower PPL, both halves lower, and paired one-sided upper NLL <0
vs V4. Report the external +1% upper PPL margin separately. A has been
reused in this research; even if passed, a fresh independent replication
is required. Do not use E, the existing publication reserve, or new downloads.
Logical optional volume stays fixed; a dual-bank oracle reads both copies
for scoring. Do not claim physical parity, memory or throughput without
actually packaging the mixed branches and charging descriptors/metadata.

### Result: no promotion

Both roles in layers 8–15, and no other roles, passed the disjoint fit
rule (mask 0x22). On A the frozen map gave PPL 12.01969 vs V4 12.02804
(−0.0694%, half effects −0.425% / +0.287%, upper +0.440%; 33/64 windows
won). The exploratory up-only reference was 11.92041, Q4_K_M 11.68322.
Against Q4 the gap was +2.880%, upper +4.351%. Neither primary nor
external gate passed. No map adopted; no physical parity or speed claim.
