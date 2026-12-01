# How much of the expert pack is actually seen during one streamed request?

Use the two exact [64-position admissions](GRANITE_FULL64_AHEAD.md), eight
scored requests each, no duplicate prompt, warmup, time comparison, new
GPU work or assets. Register before inspecting coverage. At 1, 4, 16, 32
and 64 processed positions, per request count distinct (layer,expert)
prefixes and distinct W8 tails. Denominator: 768 expert identities, or
the 768 complete paired expert files' aligned size, **not** the whole
model, shared tensors or KV. Distinguish (i) which experts were ever
needed, (ii) how many unique expert-file bytes were read, and (iii) the
actual cumulative guest file bill, including repeated reads. Never sum
unique ranges across different cold requests as if they shared a cache.

Independently reconstruct the union from the observed serial tight and
wide per-expert range bills (full W6, full W8, or W8 tail of a resident
W6). Require agreement with the ordered route/depth union at every
position, not just the checkpoints, and exact original per-budget total
file bytes. Report means and per-request ranges; full-horizon repeat
factor is total billed bytes over total within-request unique bytes.
Touching most of the pack over time is different from allocating the
whole pack at once. Guest O_DIRECT requests do not prove NAND reads.

## Result: sparse every step, broad coverage over time

Across 16 distinct cold, scored requests and both host / tracked-GPU
budgets (224/288 and 384/320 MiB), the same ranges were eventually
required. Exactly 8 of 32 experts per layer were routed at each position.
The denominator is 1,484,783,616 aligned expert bytes, not model size.
Parentheses are min–max across requests. Last two columns are cumulative
guest bytes divided by the corresponding within-request unique bytes,
aggregated as a ratio of sums.

| Positions processed | Distinct layer–experts, mean (range) | Unique expert pack bytes, mean (range) | Tight reread factor | Wide reread factor |
|---:|---:|---:|---:|---:|
| 1 | 192 (192–192) | 20.55% (20.55–20.55%) | 1.00× | 1.00× |
| 4 | 462.8 (414–509) | 50.52% (45.07–55.52%) | 1.45× | 1.36× |
| 16 | 684.7 (602–728) | 78.68% (68.31–83.85%) | 3.47× | 3.00× |
| 32 | 724.6 (625–754) | 85.73% (71.46–90.14%) | 6.30× | 5.37× |
| 64 | 738.2 (627–761) | 89.12% (71.72–93.19%) | 12.09× | 10.26× |

At 64 positions, 511.8 experts on average (306–576) needed their W8
tail at least once. Mean unique bytes per request were 1,323,296,768;
mean guest file bytes were 16,000,241,664 tight and 13,582,239,744 wide.
Thus JIT limits *simultaneous* residence even if most of the expert pack
is eventually touched. Read-ahead can hide time without eliminating
these reads. The factors are **not** block-device amplification or a
forecast of attainable cache savings. For cache-policy headroom see the
separate [residence floor](GRANITE_RESIDENCE_FLOOR.md).

Replay on either platform: `PYTHONPATH=src:scripts python
scripts/audit_granite_request_coverage.py REGRESSION_ROOT CONFIRMATION_ROOT`.
The roots are `full64-gate8-repair-v1` and `full64-gate8-confirm-v1`.
Canonical report SHA-256:
`ae4bebe12f279cabf190e376b59996c0b05d6d635fd698760447dfbc8dd83f8f`.
