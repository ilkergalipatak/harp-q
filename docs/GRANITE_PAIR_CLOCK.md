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
