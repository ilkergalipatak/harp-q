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
