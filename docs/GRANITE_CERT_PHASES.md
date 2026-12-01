# Single-request next-expert read: is there time worth hiding?

Before introducing a second read buffer or changing the native I/O path,
measure the **current certified reader** with one active request on GPU 0.
The [old phase breakdown](GRANITE_PHASES.md) used the slower, pre-certificate
validator. Do not transfer its percentages to the new decoder.

Use the existing first qualified wave from `frame-cert-v1` (two warm-ups
and eight scored prompts, 16 continuation steps each), unchanged requests,
trained frame table, W6/W8 router, maps and original two budgets. Run one
fresh phase-enabled pass at each cap in isolated, no-swap scopes. Reconcile
all score, route, history, I/O and observed range receipts against its
uninstrumented certified control. The certified build has no *extra* W8
terminal parent rehash: require the corresponding counter to be zero.
Use disjoint host phases; GPU event durations are a separate timeline.
No inference that instrumentation itself accelerates inference.

Report mean host time in actual pread, metadata, validation, copy and
wall time, and each prompt's read share. If actual pread occupies at least
10% of aggregate continuation wall time at **both** caps, trial a single
additional file read for the *next already selected expert in the same
layer* while processing the current one. Otherwise don't pursue a
two-budget read-only overlap claim on these traces. This threshold
screens opportunity, not realized latency; some pread time may already
overlap device work. Any later worker must read no unselected experts,
introduce no future-token prediction, keep KV resident, charge host
buffers, preserve exact outputs/fallback and measure actual inter-token
latency, not only throughput.

### Conditions for the reader prototype

The [serial projection loop](../native/src/granite_moe.cu) already has the
eight actual expert IDs and the W8 pair before handling its first expert.
No predictor is needed for one-deep lookahead. Preserve sorted execution
order, exact cache tiers and both projection requests. For a resident W6
hit issue no file read; for a W8 upgrade read just its real suffix. One
new aligned host slot must hold at most `Reader::pair_end(4)` = 1,933,312
bytes (W6 full pair: 1,474,560 bytes). Thread stack and metadata are
additional host charges. The guest has a hard no-swap cap, not a promised
allocation of this size. No new device arena or second KV allowed.

Only stage raw bytes asynchronously. Keep identity, length, certificate,
dependency and integrity verification on consumption, before execution or
cache publication; a failed read, wrong extent or checksum must never
publish data. Preserve fallback to an authenticated shorter prefix when
an optional stage is actually absent. No warm read of unselected experts
or crossing the current layer's router boundary. Compare to the same
certified worker on identical inputs before enabling any timing mode.

## Result: enough pread time to test; no overlap has been demonstrated

RTX 4090 GPU 0, WSL2/ext4, driver 610.88, CUDA 12.9/SM89, GCC 12,
batch 1. At each cap 10×32 forwards were checked, including warm-ups;
only the 128 continuation steps of eight scored prompts were summarized.
Full score records, routes, chosen IDs, expert I/O and native range
counters matched the old **certified** single-request control. The six
unchanged score/route/I/O files at the two caps were byte-compared on WSL.

| Per continuation step (ms, arithmetic mean) | Tight 224/288 MiB | Wide 384/320 MiB |
|---|---:|---:|
| Whole step, instrumented | 259.12 | 218.01 |
| Inside direct pread | 73.59 | 58.84 |
| Other file work (open/stat/close etc.) | 1.42 | 1.23 |
| Packet validation, exclusive of assembly | 115.43 | 96.21 |
| Body assembly | 7.18 | 6.03 |
| Host time inside H2D calls | 29.42 | 27.59 |
| Other host time | 32.07 | 28.10 |

Read share: **28.40% / 26.99%** (prompt ranges 28.00–28.66% /
26.73–27.21%). The 10% opportunity gate passed at both caps; these are
not percentages of latency saved. The separate projection-stream
intervals (22.90 / 20.98 ms) must not be added to the host buckets.
Validation is still the largest bucket. Host peaks: 234,881,024 /
317,145,088 bytes, zero swap; tracked GPU peaks: 290,611,312 /
321,282,160 bytes. The tight cgroup reached its limit: do **not** infer
that a second host buffer fits until an actual worker is admitted.

WSL `context32-v1/certified-phases-v1`. Phase build from `4e7c1d2`
with `HARPQ_GRANITE_PHASES=ON`; measurement/auditor `5730a89`. Replay
`scripts/audit_granite_phases.py CONTEXT STUDY LEDGER_SHA --certified`.
Mac replay reused the six authenticated, identical baseline contents
and reproduced the report byte-for-byte. [Evidence](evidence/granite-cert-phases.sha256).
