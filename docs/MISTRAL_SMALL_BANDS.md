# Eight-page demand when even base weights do not fit

Separate physical pilot, preregistered before new clocks. The large-budget
row/host-down experiment had zero base projection file bytes per warm token.
The archived small-budget row/scan record instead had 36 disk-sourced
projections per warm token. Test the same frozen micro policy under that
actual second capacity, not a counterfactual extrapolation.

WSL GPU 0, 4 GiB cgroup/no swap, 1,728 MiB GPU allocator ceiling, 1,008 MiB
eligible persistent GPU slots, 2,048 MiB eligible host slots. Keep existing
small-scope down dots on GPU in **all** arms (large-scope host down was not
validated here). Same physical packs, authentication, 8 CPU threads, real
GPU KV, row embedding, batch 1, two fixed 12-token requests, first four
positions outside warm statistics. Three arms: full 448 MiB synchronous
scan + individual-page selection; exact QD64 individual-page selection;
exact QD64 eight-page band selection. Reverse all arms and panel orders
for repetition 2. No match to external total-GPU residency asserted.

Require identical choices and logits across repeats, both single-page
controls bit-identical to the prior small row/scan, and banded choices,
greedy output and full FP32 logits versus the independent dense micro
oracle under the established tolerance. Verify every extent/byte, including
nonzero *mandatory* projection misses and the embedding row. Report
mandatory/optional and **total** model file/H2D bytes separately. A speed
win over an opponent requires >=10% in both pooled warm mean and p95 on
both requests; disclose repeat means and small sample. No policy changes.

## Result (2026-11-30)

RTX 4090 GPU 0, WSL2 kernel 6.6.87.2, ext4, driver 610.88, torch
2.7.1+cu126. 144 full-model forwards; 16 warm observations per cell.
All 24 greedy choices and all 768 band sets agreed with the matched dense
quantized oracle; one within-set ranking differed on WikiText. Worst absolute
logit deviations: 0.00008345 (WikiText), 0.00024701 (Shakespeare).

| Read policy | WikiText mean / p95 (ms) | Shakespeare mean / p95 (ms) | Warm file bytes/token |
| --- | ---: | ---: | ---: |
| Synchronous scan | 1238.0 / 1425.2 | 1271.9 / 1426.8 | 2,105,024,512 |
| Exact single page | 1467.0 / 1523.7 | 1481.3 / 1542.5 | 1,697,128,448 |
| Exact eight-page band | 1363.3 / 1406.8 | 1016.0 / 1110.7 | 1,697,128,448 |

Repeat means in run order (ms, WikiText; Shakespeare): scan 1418.7/1057.3;
1126.9/1416.9; single 1449.4/1484.6; 1459.3/1503.4; eight 1369.0/1357.7;
1013.3/1018.6. The scan varied substantially across orders. Eight-page
demand reduced **total model file traffic** by 19.38% and optional residual
traffic by 86.83% vs scan. All arms transferred 3,803,717,632 model bytes
per warm token to GPU; 36 mandatory projections still came from disk.
Mean and p95 beat both controls by 10% on Shakespeare only. The two-panel
latency gate **failed**. Do not pool these clocks with the host-down study.

Capacity check: under these fixed mandatory prefixes, decoding every layer
with the existing resident pools leaves at least 1,593,835,520 compulsory
weight bytes per warm token (before framing). A 31 ms target at those
capacities alone would require 51.4 GB/s of file reads before compute;
this is a constraint on *this placement*, not on other precisions/systems.
`scripts/audit_qsmall.py` covers all six run digests and per-token traces.
Archive SHA-256: `small.json`
`a5804f70c0b863742c2b69af3f8b4deb6fd485842bc8a0faec30919bab56c835`.
