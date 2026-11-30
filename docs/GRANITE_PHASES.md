# Where does the paired full Granite worker spend a decode step?

Mechanism experiment; not a deployment clock. Freeze the original first
prompt-only wave (wave 0) in both envelopes: 2 warm-up requests, 8 scored
requests, 16 prompt + 16 continuation positions each. No other wave,
weight, router, placement or model change. Tight first (224 MiB host /
288 MiB tracked device), then wide (384/320), zero swap. One fresh process
per budget on WSL2 GPU 0. Compare every request, including warm-ups, against
the [qualified paired worker](GRANITE_EXPERT_PAIR.md).

Use the optional `HARPQ_GRANITE_PHASES=ON` Release build, CUDA ON,
GCC/G++ 12, SM89. Per token, time paired extent open/stat/read/close and
its nested direct read, stage validation and its nested body assembly and
outgoing W8 digest, and the host's synchronous H2D call intervals. The
remaining host time includes orchestration, kernel launches/waits, router,
nonexpert work, and logging. The checked GPU window spans each selected
projection's dequant and GEMV on its CUDA stream (384 pairs of events per
position). Collect event durations after existing score D2H and outside
the host step clock. No extra per-projection barriers. GPU times can
overlap the host and include device-stream submission gaps; **do not add
them to the host partition**. Do not equate H2D call time with DMA time,
or the direct-read interval with physical flash latency.

Reject missing, duplicated or reordered timings, changed generated history,
score/route/I/O bytes, memory violation, or incomplete direct reads.
Require all 320 positions and verified independent repetitions of the
qualified payload in both budgets. Summarize measured continuation
positions only (128 per budget); include mean ms and share of total wall,
individual prompt means and a comparison with the original wave's wall
as an instrumentation sanity check, not a causal overhead estimate. Use
the largest exclusive host component to select the next isolation test;
inconclusive if it is unattributed. Never turn this diagnostic into a
10% deployment pass.

## Result: the host spends more time checking expert packets than reading them

All 640 model positions passed the full score, route and I/O checks; no
swap or OOM. The following means exclude both warm-ups and prompt
positions: **128 continuation steps from eight distinct prompts per
budget**. Same trained native paired decoder, batch one, WSL2/ext4,
RTX 4090 GPU 0, driver 610.88, CUDA 12.9.86, GCC 12/SM89.

| Mean ms per continuation step | Tight (224/288 MiB) | Wide (384/320 MiB) |
| --- | ---: | ---: |
| Direct read inside the file call | 65.85 | 56.06 |
| Remaining extent call (includes open/stat/close) | 1.53 | 1.35 |
| Packet validation, excluding body assembly | **296.44** | **248.04** |
| Body assembly | 7.52 | 6.24 |
| Host time in H2D calls | 31.03 | 38.90 |
| Other host step time | 49.94 | 49.86 |
| **Measured wall time** | **452.30** | **400.45** |
| Nested within validation: W8 outgoing parent digest | 8.54 | 8.59 |
| Separate timeline: selected GPU projection intervals | 43.93 | 43.73 |

Validation accounted for **65.54% / 61.94%** of aggregate step wall
time; individual prompt shares ranged from 63.75–66.15% tight and
59.59–62.86% wide. This bucket includes full-stage SHA, frame hashes,
CRC, header/parent/padding checks, and loop overhead. It is not a
measurement of SHA alone. W8's unused outgoing digest was only 1.89% /
2.15% of wall. File reads were 31,544,475,648 / 26,362,871,808 logical
bytes in the two scored waves. Peak cgroups were 234,881,024 / 315,969,536
bytes; tracked device peaks 290,611,312 / 321,282,160 bytes. Original
uninstrumented qualification-wave means were 453.39 / 403.26 ms; neither
their ordering nor their differences are deployment gains.

**Decision:** target repeated full-frame validation passes, not weaker
integrity, changed routing or a larger cache. The [frame-enrollment
control](GRANITE_FRAME_CERT.md) tests that proposition. The dominant
component under this one WSL setup need not dominate a different host.

Worker `5448284`, auditor `13e625c`, WSL `context32-v1/phases-v1`.
Replay `PYTHONPATH=src:scripts python scripts/audit_granite_phases.py
CONTEXT STUDY LEDGER_SHA`. WSL checked original outputs. Mac verified
the new binaries, actual logs and receipts; six already sealed score,
router and I/O files matched the fresh content digests and were reused.
Both produced the [same verified report](evidence/granite-phases.sha256).
