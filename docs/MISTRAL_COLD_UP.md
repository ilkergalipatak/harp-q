# Mistral: should we skip the lowest-gate up rows entirely?

**Decision: no.** On this calibration panel, dropping even the lowest-ranked
8 of 112 groups per layer increased perplexity by 2.98%. This rejects
zeroing those groups; it does not reject loading a required packet just in
time, keeping it in RAM, or skipping an unselected MoE expert. No change
to the served model, packet ancestry, or always-executable base.

## What was tested

Existing Mistral-7B-v0.1; Windows/WSL2, ext4 VHD, RTX 4090 physical GPU 0,
driver 610.88, PyTorch 2.7.1+cu126. Two fresh 4 GiB host-RAM, zero-swap
scopes each traversed the full 32-layer graph. These were layer-major
quality runs, **not** serving-memory or timing measurements. Each peaked
at 4,294,967,296 B host memory and 5,513,412,608 B CUDA reserved, with no
OOM kills. Six arms per run, no new weights or data.

For each token and layer rank the 112 physical groups of 128 up rows
by the sum of squared current SiLU gate values, before seeing the up
projection or the target. In the diagnostic, zero the lowest K groups'
up outputs. Keep the same 20 highest-priority W4 purchases, all their
ancestors and the 60/12 down budgets. Down ranks follow the altered
activation, not the stock trajectory. The quality oracle computes dense
intermediates; a zero there does **not** establish a skipped read.

The independent evaluator scores the last 48 next-token targets in each
of 32 existing 64-position windows (1,536 predictions). Raw predictions
for the unchanged network and K=0 match the historical baseline bit for
bit. Across the two fresh GPU runs, all six prediction files and the
full saved probe archive also byte-match. Both audits return the same
numbers; only the source run receipt differs. This is deterministic
reproduction on the *same* text, not an independent language benchmark.

| Groups skipped per layer | PPL (lower is better) | Change from K=0 | Simultaneous one-sided upper change |
|---:|---:|---:|---:|
| 0 | 11.18817 | — | — |
| 8 | 11.52106 | +2.98% | +4.63% |
| 16 | 11.88488 | +6.23% | +9.66% |
| 32 | 12.88378 | +15.16% | +21.76% |
| 48 | 15.11170 | +35.07% | +47.81% |

The screen required both half-panel changes and the upper bound to be at
most +1%, and at least 64 MiB of potential parent H2D savings per token.
The bounds use 20,000 paired window bootstrap resamples, one-sided
Bonferroni correction over four comparisons. No arm qualifies. At K=16,
the two halves give +6.02% and +6.44%. On two fixed probe positions across
all 32 layers those 16 groups still carried 8.85% of gate energy on
average. That percentage is not an attribution of language loss.

## Bytes: layout calculation, not a measurement

An up parent occupies 37 × 4096 B on disk and supplies a 36 × 4096 B
payload to the GPU. At K=16, omitting 16 row groups (2,048
channels) per layer avoids a nominal 32 × 16 × 147,456 = **75,497,472 B
(72 MiB) of up-parent H2D per token**. No down-column savings: the down
parent is not addressable in this layout by those input groups.

| Warm host placement | Calculated up-parent guest read reduction per token |
|---|---:|
| 2 GiB RAM limit; only layer 0's up parent resident | 31 × 16 × 151,552 = 75,169,792 B |
| 4 GiB RAM limit; all up parents resident | 0 B |

These figures exclude initialization, optional frames, fragmentation,
indexing and activations. An up-only physical replay is prepared for the
two fixed positions (window 0/position 16 and window 16/position 32).
It authenticates all 32 parents at startup, charges that separately, and
tests both budgets with deliberately uncached optional up frames.
**Pending: that replay has not run.** No candidate SSD-device, PCIe
hardware, throughput, mean or p95 advantage has been measured. WSL guest
direct-I/O counts will not be described as physical SSD NAND traffic.

## Evidence and next experiment

Use the existing `scripts/run_conditional_up_wsl.sh cold-up ROOT D`
in a fresh directory with the pinned calibration inputs and staged source.
Run `PYTHONPATH=src:scripts python scripts/audit_cold_up.py D/cold-up FIT.npy NEW_REPORT.json`
with the separate 65-token label panel. [SHA-256 ledger](evidence/mistral-cold-up.sha256)
names the private WSL receipts; no model weights or raw arrays in Git.

For the pending byte diagnostic, run `bash scripts/run_cold_replay_wsl.sh ROOT D GIB`
once per budget (2, 4), then `PYTHONPATH=src:scripts python scripts/audit_cold_replay.py D D/cold-up NEW_REPORT.json`.
Before any new quality approximation, test an **exact** alternative:
where up parents are already in RAM, compute selected W2 groups there
and transfer their outputs, not their weight bodies. Require agreement
with stock first, charge returning the activation to CPU and the group
outputs to GPU, then measure total decode latency including CPU work.
No storage saving is expected solely from relocating a RAM-resident dot.
Do not promote the skipped-group variant or open another model family
on this evidence.
