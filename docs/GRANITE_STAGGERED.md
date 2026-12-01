# Event-triggered arrival: do two Granite requests still share real packets?

Use the unchanged full Granite native decoder on WSL2, GPU 0 only.
The second request is ineligible until the first has emitted its first
ID (after processing input position 15). Never idle to form a batch.
After release both lanes advance by one position per tick until EOS or
16 emissions, then finish any remaining lane alone. There is no new
expert prediction, precision or KV sharing. This is a deterministic
arrival event, **not** a network traffic or randomized arrival model.

Before a GPU run, freeze the [original pilot](GRANITE_TWO_READY.md) pair
0 and the seven [previous adjacent pairs](GRANITE_SEVEN_PAIRS.md), both
lane orders, no new model, prompt or download. Replay actual ordered
routes and score-derived stop positions. Retain the real static slot map
from cold entry through the entire pair. Compute file and H2D bytes for
all prompt and emitted-token work, for warm-cache serial, simultaneous
and staggered schedules. First reproduce every per-pair physical serial
and simultaneous byte bill exactly, both caps. Report the pilot separately.
Admit the physical pilot only if the other seven pairs save both kinds
of bytes in both orders in every pair/cap and pooled reductions are at
least 5% at both caps in both orders. Do not move the offset if it fails.

If admitted, run pair 0 at 224/288 and 384/320 MiB host/tracked GPU
in four fresh full-trace scopes (serial vs staggered) then eight
independent compact clocks. Within each cap run the existing balanced
four periods, forward then reversed, with staggered replacing simultaneous.
Require exact independently qualified vocabulary score bits, ordered
routes, model-chosen next IDs, all native read sizes/offset sums and
H2D bills, no swap, and both clock orders matching forecast bytes.
Compare aggregate throughput and *both* lane positions' TTFT/completion
from their own arrival, and pooled ongoing ITL (mean/p95); the second
arrival is timestamped at the first lane's first emission **even in serial**.
No artificial sleeps. A single registered pair is a physical pilot, not a
population latency or journal-quality superiority result.

## Traffic forecast (not a staggered GPU clock)

Both machines reproduced the byte forecast identically. The trace model
matched every **measured** serial and simultaneous bill on all eight
pairs × two budgets × both orders before admitting the changed schedule.
The seven nonpilot pairs all had 31 processing positions per lane (16
prompt IDs, 16 emissions; the last prompt position emits the first ID).
Delayed release gave 15 common ticks per pair rather than 31. These
overlap the leader's generation with the follower's prompt processing,
not two post-prompt output streams. Both lanes retain their own live KV.

| Nonpilot pairs pooled | File savings, forward / reverse | H2D savings, forward / reverse | Pairs saving both, each order |
|---|---:|---:|---:|
| 224/288 MiB | 6.43% / 6.26% | 7.33% / 7.07% | 7/7 |
| 384/320 MiB | 5.71% / 5.66% | 6.82% / 6.57% | 7/7 |

Denominator: expert packet bytes when serving these same two requests
serially, **without resetting the compressed cache between them**. This
does not measure NAND wear, all PCIe traffic, or wall time for seven pairs.
Run `scripts/screen_granite_staggered.py ABSOLUTE_CONTEXT32_DIR`.

## Physical pilot: traffic fell, stream smoothness did not improve

Same GPU 0, WSL2/ext4, driver 610.88, CUDA 12.9/SM89, GCC 12. Four
full-trace qualifications and eight nonoverlapping fresh clock processes.
Both lanes produced 16 IDs and matched all independent vocabulary-score
bits, ordered routes and predicted packet bills. No change to the tracked
device peaks (292,415,616 / 323,086,464 bytes), no swap. Shared BF16
weights were resident, expert packets fetched on demand; no timed warmup,
startup or network. Disk counts are direct expert-file bytes, not NAND.

| Host / tracked GPU MiB | Token/s serial → delayed | Throughput change by order, forward / reverse | File savings forward / reverse | H2D savings forward / reverse |
|---|---:|---:|---:|---:|
| 224/288 | 2.165 → 2.326 (+7.41%) | +5.53% / +9.32% | 4.68% / 5.94% | 5.63% / 7.15% |
| 384/320 | 2.497 → 2.535 (+1.54%) | +5.34% / **−2.00%** | 4.20% / 5.16% | 5.14% / 6.47% |

| Budget | First ID, leader / follower (s), serial → delayed | Completion, leader / follower (s), serial → delayed | Pooled mean / p95 ITL (ms), serial → delayed |
|---|---|---|---|
| Tight | 3.69 / 7.33 → 3.68 / 6.37 | 7.11 / 11.09 → 9.81 / 10.08 | 240 / 271 → 328 / 432 |
| Wide | 3.29 / 6.27 → 3.49 / 5.86 | 6.21 / 9.52 → 9.15 / 9.13 | 205 / 233 → 298 / 394 |

TTFT and completion start at **each lane's own release**. Both policies
serve the leader alone through its first emission; its observed TTFT
difference is not caused by packet sharing. The follower started receiving
output sooner in both budget averages, but the leader finished later and
ongoing token gaps grew. No reliable across-order speed win at wide;
do not promote delayed pairing to a single-user latency policy.

Native `111ed9f`, protocol `524eeec`, auditor/worker `4e7c1d2`, WSL
`context32-v1/staggered.SwSajB`. An initial preflight supplied a literal
`..` path; it exited before compiling or running a model. Use the canonical
`forecast-pass.json`, not the empty initial file. Replay
`scripts/audit_granite_staggered.py STUDY QUAL_SHA --clock CLOCK_LEDGER_SHA`
(omit `--clock` and use the qualification **ledger** for qualification).
Both primary JSON reports were byte-identical on independent Mac replay.
[Evidence](evidence/granite-staggered.sha256).
