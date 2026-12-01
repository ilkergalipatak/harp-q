# Width-one down queue: prospective within-host crossover

Use the existing WSL GPU 0, model, authenticated compact leaves, learned
table and qlang fit row 0. No downloads or publication documents. The
qualified selective decoder made about 1,835 separate direct down ranges
per warm position. Is replacing body preads with the already-qualified
depth-64 io_uring queue enough to improve *actual full-model decode*?

Three successive blocks, one process per arm in the fixed orders SQF,
QFS, FSQ. S = selected serial, Q = selected queue, F = full upper. Same
GPU/cgroup caps and per-arm weight slots as the previous qualification.
S/Q use identical qualified union prompt, kernels, prefix, table, checksum
and per-row precision masks. Only Q uses the body queue in width-one decode.
F uses its qualified full-MC1 path. Supply 16 ready prompt tokens, two
untimed-for-summary width-one warmups, six measured width-one tokens.
Every position has live CUDA KV. No future ranks/labels/donor material
in the serving process. Never flush machine caches; no concurrent trials.

Require exact 24-position logits and up/down ranks against the sealed
per-arm donors, independent per-step file/H2D reconciliation, identical
S/Q byte bills, checked SQE/CQE addresses and byte counts against the
actual ranks. Record per-layer host time for direct read wrappers
(including buffer management), body split/verification, packing/staging,
and separate CUDA H2D/GEMV event durations on S/Q. GPU intervals may
overlap CPU work; do not subtract them from host wall. The phase
instrumentation is identical in S/Q; F wall is a comparator, not a
controlled attribution to one kernel. Report mean and p95 by block,
not a pooled confidence interval from temporally adjacent tokens.
Advance Q only if both its mean and p95 improve by at least 5% versus S
in **each** block with all correctness checks. Compare with F separately.
A positive result is within this machine, context and panel, not a
publication-quality speed, quality or cross-model claim.
