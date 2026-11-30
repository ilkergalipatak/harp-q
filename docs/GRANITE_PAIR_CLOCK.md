# Independent timing gate: two physical deployments of the self-fed Granite worker

Prospective; no admission timing may be scored. Start only after both
budgets pass the [paired native gate](GRANITE_EXPERT_PAIR.md). A is the
existing per-projection extents and inputs-then-outputs traversal. B is
paired expert extents and expert-first traversal. Compare deployments,
not a pure disk-latency intervention. Both opt-in flags are compiled into
the **same executable per budget**, with the same verified full-precision
shared bank, KV, learned routes, W6/W8 policy and code placement.

Sixteen new non-overlapping GPU 0 processes on WSL2/ext4. For each budget
(224/288 then 384/320 MiB host/tracked GPU, no swap) run A,B,B,A.
Each period has two prompt-only waves covering the same 16 scored
requests; forward waves and sentences on even periods, reverse both on
odd periods. Keep the first two warm-ups in every wave unscored and in
their original order. No calibration, fresh samples or EOS censoring.
Sixteen input IDs and sixteen native continuation IDs per request.
No simultaneous benchmark, measurement-triggered retry or switching candidates.

Each warm-up and scored request must reproduce the already qualified
worker for its layout: actual first-argmax chain, full score bits, ordered
routers, applied ranges, tiers, file/H2D bytes, successful opens/reads
and offsets per position. The independent supervisor verifies the cgroup
and allocation guard. A missing or failed period invalidates the study.
Keep failures. Never mount reference results in the measured process.

Use only the synchronized instrumented forward intervals at indices 16–31,
not setup, prefill, TTFT or whole-service latency. 512 intervals per layout
per cap, two repeats of **16** paired prompt clusters. Existing
`granite_workload.clock_panel` thresholds and bootstrap unchanged:
mean and p95 B/A ≤0.90, ≥12/16 paired prompt-mean wins, 5,000 prompt draws
(seed 620420), one-sided upper 95% mean ratio <1. Report period means,
budget-specific pass/fail and exact calls and bytes; no external runtime
or held-out language-quality conclusion. Report a joint win only if both
budgets pass. If speed is ambiguous, do not substitute qualification times.

### Moving the evidence without transferring repeated scores

Keep the original outputs on the GPU host. After its complete raw audit,
copy the original `period.json`, `native.log` and `io.txt` for all 16
periods, plus the clock ledger and result. A replay host that already
holds the sealed self-feed and paired qualification archives can use
`scripts/granite_clock_content.py CONTEXT CLOCK CLOCK_LEDGER_SHA`. It
checks the source digests, reorders **whole request slices** as specified
above, and reconstructs each score/route blob only if its bytes match
the fresh GPU worker's measured SHA-256. It does not generate timings,
I/O counters, receipts or any new model outputs. Then rerun
`scripts/granite_pair_clock.py CONTEXT CLOCK --qualified-ledger-sha QUAL_SHA`
and compare the output byte-for-byte to the GPU-host report. Record this
as content-addressed replay, not independent execution of the model.

### Result: consistent gains, short of the registered 10% threshold

RTX 4090 GPU 0, WSL2/ext4, driver 610.88, CUDA 12.9.86, GCC 12/SM89;
batch one. All 16 distinct scopes completed with no swap or OOM. Every
measured request matched the qualified scores, routes and physical I/O
trace for its layout. Each row below has 512 continuation intervals per
layout but only **16** paired prompt clusters. No external runtime was timed.

| Host / tracked GPU (MiB) | Mean ms: per projection → paired | p95 ms: per projection → paired | Mean / p95 reduction | Wins | Upper 95% mean ratio | Registered pass |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 224 / 288 | 487.76 → 453.49 | 509.47 → 474.48 | 7.03% / 6.87% | 16/16 | 0.9312 | No |
| 384 / 320 | 431.92 → 402.36 | 463.77 → 434.29 | 6.84% / 6.36% | 16/16 | 0.9329 | No |

The two ABBA period means (ms) were 487.90 and 487.62 for tight A,
453.96 and 453.03 for tight B; 432.44 and 431.40 for wide A, 402.50 and
402.22 for wide B. Per traversal of all 16 scored prompts, expert read
calls fell 85,134 → 42,567 and 74,810 → 37,405. Guest file / expert
H2D bytes did not change: 63,414,829,056 / 62,556,930,048 tight;
53,362,753,536 / 58,532,659,200 wide. These are not NAND transactions.
Pairing reduced latency on these prompts, but **neither budget passed**:
both mean and p95 ratios had to be ≤0.90. Keep the gate closed; do not
retune the threshold or rerun on these prompts to turn this into a pass.
The intervention also changed compute traversal, so it does not isolate
the cost of an individual SSD call.

The [16 fresh period seals](evidence/granite-pair-clock.sha256) and source
`34ea0be` identify the WSL archive `context32-v1/paired-clock-v1`.
Actual logs and I/O traces transferred to Mac; 32 score/route blobs
reconstructed and checked against their measured SHA-256. The independent
analysis returned byte-identical JSON on both hosts:
`56fd982de246832070c7953a950704d6485ca70605194f0aa83ae978f976ef30`.

### Is the terminal packet digest a promising next optimization?

The paired reader hashes the complete stage image, each frame body, and
each full padded frame. The last of these is normally needed as the next
stage's parent. At W8 there is no fifth stage, and the retained cache parent
is the W6 digest. This makes **only the outgoing W8 frame digest** an
unused result. The W8 image and body must still be authenticated, its incoming
parent checked, and its CRC and padding verified. No check was removed.

Replay `scripts/granite_digest_work.py PAIRED_NATIVE_ROOT` on the two sealed
qualification waves per budget: 16 scored prompts × 16 continuation forwards
per budget, no warm-ups. Reconstruct each actual file byte count before
counting SHA inputs, including hits and suffix-only reads.

| Budget | Actual file bytes | Input bytes to the three stage SHA operations | Of which terminal frame SHA |
| --- | ---: | ---: | ---: |
| Tight | 63,414,829,056 | 181,735,489,536 | 5,637,144,576 (3.10%) |
| Wide | 53,362,753,536 | 152,919,539,712 | 5,637,144,576 (3.69%) |

That is 196,608 terminal calls in each budget. These are reconstructed
hash input bytes, **not** elapsed CPU time, extra disk reads or a bound
on speedup. This screen does not justify a new GPU clock on its own.
Profile validation versus I/O and projection compute before changing the
reader. The previous two failed 10% latency gates remain failed.
Mac and WSL reproduced identical analysis bytes (source `50c4ed9`):
`05745fa509205935055a55868fbd11e8fb71053194d28a9917190498482cd9be`.
