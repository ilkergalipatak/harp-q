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

## WSL result: queue helps, full upper still faster

Nine separate executions on the same Windows/WSL2 boot, GPU 0 RTX 4090,
driver 610.88, Ubuntu 26.04, kernel 6.6.87.2, ext4, PyTorch 2.7.1+cu126.
Mistral-7B-v0.1, batch 1; same 16-token prompt, 2 warmups, 6 measured
teacher-forced positions per run, no competing experiment during timing.
Host 2 GiB/no swap, CUDA allocator capped at 1,728 MiB, same weight-pool
capacities. Read counts are from the guest's successful O_DIRECT calls
(not physical NAND); H2D counts cover weights and embedding row, not
all PCIe transfers.

| Block, execution order | Serial mean / p95 (ms) | Queue mean / p95 (ms) | Full upper mean / p95 (ms) |
|---|---:|---:|---:|
| 1: S Q F | 3,107 / 3,121 | 2,434 / 2,640 | 2,071 / 2,124 |
| 2: Q F S | 3,105 / 3,115 | 2,570 / 2,714 | 2,094 / 2,131 |
| 3: F S Q | 3,106 / 3,121 | 2,496 / 2,646 | 2,078 / 2,130 |

The predeclared 5% internal gate passed in each order: mean −17.21% to
−21.68%, p95 −12.86% to −15.41%. The queue was **slower than full** in
all orders (mean +17.52% to +22.75%; p95 +24.19% to +27.35%). These
are blockwise ranges, not confidence intervals. The repeated positions
are deliberately identical to isolate the implementation; they are not
54 independent prompts or estimates of production p95.

All 6,912,000 logits and all recorded up/down ranks across the nine
histories matched their respective sealed donor bitwise. Both selective
arms read 3,737,067,520 file B and transferred 4,047,249,408 H2D B per
warm token, vs 3,975,749,632 and 4,281,999,360 B for F. Per six measured
positions both selective arms requested 10,783 body ranges: serial used
10,783 body preads, queue **192 positive submissions for the same 10,783
completed reads**. Each made another 192 separate catalog reads. No
unselected gap or checksum waiver; an I/O submission is not a data packet.

Per token, summing the 32 down layers and averaging within each block:
serial body-read wrappers took 468–474 ms versus 109–114 ms queued;
body extraction + SHA-256/CRC32C verification 138–139 vs 126–127 ms;
metadata reads 9–10 ms; wire packing/pinned staging 26–28 ms. H2D CUDA
event intervals 70 vs 51–60 ms and GEMV intervals 69–73 vs 32–36 ms.
The same compute kernel ran in S and Q. Stream-event brackets are not
pure kernel instruction time; CPU scheduling/launch gaps can affect
them. These clocks are **not additive**, and the full upper operator is
different. Only the change of the complete selected-body reader (serial
vs batched) is isolated. In particular the remaining ~0.36–0.48 s/token
gap to F cannot be assigned entirely to verification or disk latency.

Recovery: in `down-fallback-v1/full-history-v1/decode-queue-v1`, blocks
are `b1` through `b3`, workers `decode-{serial,queue,full}`. Use
`scripts/run_fallback_history_wsl.py` as in the [parent study](MISTRAL_FALLBACK_HISTORY.md)
with the corresponding `--arms decode-ARM`, adding the qualified
`--down-ring .../band-queue-v1/mbl-ring.so` for Q; use the full fused
MC1 library instead of the compact operator for F. Audit with
`scripts/audit_fallback_decode_queue.py HISTORY_ROOT QUEUE_ROOT NINE_RAW_SHAS`
in the declared execution order. See [pins](evidence/mistral-fallback-decode-queue.sha256).
Mac independently reproduced `verified.json` byte for byte from all nine
sets of raw arrays, the donor histories, and native receipts. Do not rerun
those six identical positions and call them a larger evaluation.
