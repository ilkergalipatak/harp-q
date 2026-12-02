# Ready-session decode clock for the actual HQLAN001 learned prefix

Prospective comparison: unchanged learned HQLAN001 parent plus middle
versus unchanged static SQ3A0001 on the full Mistral graph. Not the
earlier HARP-1904 clock. No retraining, new text, or new model.
WSL guest ext4, GPU 0 only, 16 GiB allocator limit, 4 GiB host cgroup
with no swap, zero persistent gate/up cache, same 227 resident tensors.
The KV cache and activations stay on GPU. Stream gate/up only. Mask the
terminal pack/index and the old residual pack out of the worker's view;
do not count an eager full-bank admission scan as inference traffic.

Run a pre-clock all-layer SHA comparison of the GPU-decoded HQLAN matrices
against the independent native-digit CPU oracle. Read only via checked
O_DIRECT/preadv with CRC32C, SHA-256 and parent binding; 448 groups of
eight stripe pairs per forward. Check ordered per-stream counts, guest
bytes, reference top-1, known-target logit and log partition, KV length
and residency each step. Ready-session TTFT = synchronized 16-token
prefill through first argmax; then eight single-token teacher-forced
decode steps. One warmup per arm on row 4; four matched prompts (rows
0–3), alternating which arm goes first. The two arms have different
weights; compare each to its own pinned no-KV reference.

Primary: median decode across 32 measured steps per arm. Also report
p95, TTFT median, per-prompt medians, actual direct calls and guest
bytes per forward, and memory peaks. Require >5% faster median, no worse
p95/TTFT, and faster median in ≥3/4 prompts to claim a pilot latency
advantage. Otherwise report the loss or inconclusive outcome. Never
promote to a new model family on a systems micro-panel alone.

## Measured outcome

| Per arm: 4 matched requests, 32 measured decode steps | Static SQ3A0001 | Learned HQLAN001 |
|---|---:|---:|
| Ready TTFT median, ms | 1,553.33 | 2,067.71 |
| Decode median, ms | 1,558.03 | 2,074.68 |
| Decode p95, ms | 1,637.09 | 2,125.24 |
| Guest O_DIRECT payload per forward, MiB | 1,568 | 1,596 |
| Direct reads per forward (static / parent / middle) | 448 / 0 / 0 | 0 / 448 / 448 |

**No speed win.** Median decode was 33.16% slower, p95 29.82% slower,
TTFT 33.11% slower, and all four prompt medians favored static. Dynamic
KV stayed on GPU; zero terminal reads, unchanged 227 common tensors, all
64 HQLAN gate/up GPU matrices matched their CPU oracle bitwise. Actual
guest bytes matched each per-step bill. Maximum absolute deviation from
each arm's archived target logit or log partition: 2.29e−5; all argmaxes
matched. Shared-session peak: 14,652,801,024 B device reserved (PyTorch)
and 4,294,967,296 B guest cgroup, no OOM. RTX 4090 GPU 0, driver 610.88,
PyTorch 2.7.1+cu126, deterministic FP32, TF32 off. Ready-session
teacher-forced timings, not cold TTFT, NAND telemetry, or a native
static-serving throughput comparison. The earlier calibration PPL win
for this prefix does not imply a speed win.

WSL: follow the [parent clock](MISTRAL_THREE_BIT_DECODE_CLOCK.md)
environment. Set P to the learned HQLAN001 bank. In a fresh cwd invoke
`scripts/clock_protected_middle.py clock` inside the 4 GiB/no-swap scope;
bind /dev/null over P/tail.pack, P/tail.idx and B/res.pack. Then run
`scripts/clock_protected_middle.py audit` there. Private original path:
`lane-screen.LByGKP/middle-clock.xJ6yyN/paired`. Only [receipt hashes](evidence/mistral-lane-clock.sha256)
are tracked; the WSL probe used its already installed clock and decoder.
