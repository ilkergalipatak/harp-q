# Can two ready Granite-MoE requests actually share expert packets?

Offline screening while the dense Mistral qualification runs; no new
prompts, model, GPU workload or speed claim. Use the certified, pinned
Granite clock qualification: the original sixteen independent requests,
two waves, first registered order. Pair adjacent scored requests within
each wave, never warm-ups, never optimize partners by route. Compare the
16 already-emitted continuation positions at equal step, same layer only.
Count overlap in top-eight and top-two experts. For a shared expert,
count its W6 file base only when both single-request traces read it,
and its W8 refinement only when both requested top-two precision.
For H2D count base when both transferred it. Reconcile each original
bill, each rank and trace SHA before reporting.

This computes potential duplicate traffic removed by sharing identical
stage payloads, **holding original prior residency fixed**. It does not
simulate a new warm-cache state, grant free GPU memory, or permit loading
an unselected expert. A real two-request MoE test is worth prioritizing
for traffic if this accounts for at least 10% of original expert file
and H2D bytes at both budgets. No extrapolation to all model bytes.

## Result: there is a measurable overlap to test physically

Eight adjacent pairs × 16 decode positions × 24 layers = 3,072
pair/position/layer observations. The two lanes selected **8,225 common
experts** (2.68 of eight per layer on average), including 943 occurrences
where both requested the W8 refinement (0.307 of two). The two budget
views have the same routes; do not double the sample. A matching expert
is not synonymous with a matching disk read.

| Host/tracked GPU MiB | Original file B | Overlapping file B | Fraction | Original H2D B | Overlapping H2D B | Fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 224/288 | 63,544,590,336 | 8,172,568,576 | 12.86% | 62,619,549,696 | 9,119,662,080 | 14.56% |
| 384/320 | 53,626,699,776 | 6,293,979,136 | 11.74% | 58,551,828,480 | 7,928,610,816 | 13.54% |

Both pass the prospective feasibility threshold. The denominator is
expert traffic only. No two-request Granite inference has been timed or
run in this study. Next: an authenticated, on-demand W6 base shared only
when both active routes demand it; W8 suffix only for its requesting
lane(s). Preserve each lane's mathematical precision and separate KV,
including when the same expert ranks top-two in one request only.
Check full logits, routes, emitted IDs and actual I/O against two serial
generations before any clock.

Recreate with `PYTHONPATH=src:scripts python scripts/screen_granite_two_ready.py
PATH/TO/context32-v1/cert-clock-v1`. Preregistration `f62db0c`, evaluator
`95df8fd`; [previous artifact pins](evidence/granite-cert-clock.sha256).
Mac/WSL result SHA-256: `989d79e0b92c53473b46a3926c2ce00634b8310c27eff7c18e3b9be4bedbc4ca`.

### First physical boundary gate (before the run)

Use the [existing independent Granite operator capture](GRANITE_NATIVE.md),
not the 16-request screening panel. Pair the two distinct seven-token
histories at equal positions: 168 pairs of trained layer inputs. Recompute
both routers from the inputs; a worker must not see expected routes or
outputs. Use a cold per-layer expert union (no persistent expert cache).
For each selected expert direct-read and authenticate the larger requested
prefix once; GPU projections must each use **their own** requested depth.
Release/reuse the current expert scratch, never build dense unions.
Require the complete native operator record from each lane (including all
selected intermediate vectors, router order, gates and mix) bit-for-bit
against its original independent native output. Verify file reads, requested
identities and weight-copy payloads against per-expert geometry, including
at least one mixed-depth case. No new latency or full-generation claim.

### Native boundary result: only the selected union was read

WSL2/ext4, RTX 4090 GPU 0, driver 610.88, CUDA 12.9 / GCC 12 / SM89.
The C++/CUDA operator loaded one expert's authenticated paired input/output
prefix, reused its compact GPU buffer, and ran each lane at the requested
depth. All **336** independent records matched bit-for-bit: router scores,
ordered IDs, gates, up, activation, down and final expert mixture. Across
168 layer pairs there were 698 shared occurrences, 164 at different
depths. The 1,990 actual direct reads were precisely the selected union;
no unselected expert was read. The union read 3,188,064,256 file bytes
and copied 2,760,572,928 expert bytes H2D. Independent cold requests for
the same routes require 4,271,898,624 / 3,699,376,128 bytes: **25.37% /
25.38% less**. The Linux process file counter agreed exactly.

Scope: 384 MiB host, no swap; 140,746,752 B peak. Native tracked GPU
model allocation 4,874,432 B under a 320 MiB ceiling, not total VRAM.
No prior expert residency and no end-to-end timing. Do not transfer this
25% to the separate cache-aware 16-prompt trace screen above. No model
download. Next: integrate the selected union into the actual two-request
full Granite decoder with private live KV, prefix cache budgets and real
stops; qualify full-vocabulary scores and routes before timing.

Reproduce the private compiler and runtime mounts with
`bash scripts/run_granite_ready_boundary.sh build|run ROOT SRC NATIVE_STUDY FRESH_STUDY`
(invoke build and run separately, run only after GPU 0 idle/lock check).
Audit with `PYTHONPATH=src:scripts python scripts/audit_granite_ready_boundary.py
NATIVE_STUDY FRESH_STUDY PERIOD_SHA IDLE_SHA`. Source `985369f`; Mac
reproduced the WSL report byte-for-byte. [Checksums](evidence/granite-ready-boundary.sha256).

### Full live decoder: qualification, not a latency measurement

On the same WSL2/ext4 GPU 0, two independently self-fed requests now share
one weight bank, expert staging area and W6 prefix cache. Each owns its
device KV, hidden state, router order, precision and stop. The serial arm
also retains its expert cache between requests. The first two scored
16-ID prompts of the frozen cert-clock panel were chosen by position, never
by route overlap. Stop at 16 generated IDs or EOS (0), whichever is first.
Both reached 16. Across 62 input positions in each run, all 49,152 scores
and 24 ordered top-eight routes matched the independent single-request
decoder bit-for-bit. There were 2,104 shared expert selections, including
734 at different requested depths. No unselected expert read was found.

| Host / tracked GPU cap, MiB | Expert file GB: serial → paired | Expert H2D GB: serial → paired |
|---|---:|---:|
| 224 / 288 | 15.191 → 13.217 (−12.99%) | 15.106 → 12.813 (−15.18%) |
| 384 / 320 | 12.818 → 11.358 (−11.39%) | 14.107 → 12.141 (−13.94%) |

Decimal GB, includes prompt processing. The guest process read counter
matched the direct-read bytes exactly. This does not measure physical NAND.
Tracked GPU peaks were identical within a budget (292,415,616 / 323,086,464
bytes respectively); all four groups had zero swap and no OOM. Raw
per-expert traces, routes and scores are qualification diagnostics, not a
clock or an external quality test. WSL study: `context32-v1/live-ready.Pnsf8n`.
Build with `build_granite_pair_wsl.sh`; launch each budget/policy with
`scripts/run_granite_live_ready.py ROOT STUDY BUDGET ARM EXE_SHA`. Run
`PYTHONPATH=src:scripts python scripts/audit_granite_live_ready.py STUDY LEDGER_SHA`.
The Mac replay regenerated the same canonical report from the raw receipts
and the sealed frequency ranking. [Checksums](evidence/granite-live-ready.sha256).

### Independent clock protocol

Use the same frozen two prompts, stopping rules, placements and caps. First
repeat all four detailed qualifications on the actual clock build. Only
after replaying that qualification, admit eight **new** processes: tight
serial/paired/paired/serial, wide paired/serial/serial/paired; reverse prompt
order in periods 2 and 3 (zero-based) at each cap. Each arm therefore sees
both orders. Each begins with empty expert cache and private KV, no timed
warm-up. Before each run verify GPU identity and idle state; mask other GPUs.

Use a monotonic native clock after shared-weight admission, immediately before
first prefill, through the synchronized choice of the last generated ID;
this is neither cold startup nor network TTFT. Keep equal-volume full score
and route witnesses. Suppress per-expert text formatting in timed workers;
instead reconcile per-step native open, pread, offset, byte, H2D and residency
totals against the independently qualified routes and placement. Audit *every*
measured score and route again. Compare total emitted IDs / total makespan
over both repeats, both request-order ratios, queue-inclusive first-token
latency by service position, and mean/p95 within-request inter-token latency.
Two prompts do not establish a population confidence interval or an external win.

### Measured service result: more aggregate tokens, longer intervals per request

The four new qualifications and eight independent service clocks passed. All
measured scores, routes, native feedback chains, expert H2D and direct-read
counters matched the replay. Same WSL2/ext4 RTX 4090 GPU 0, driver 610.88,
SM89/CUDA 12.9, no swap. Times below are model-ready native seconds; score
copies, route witnesses and per-step counters remain enabled in both arms.

| Host / tracked GPU MiB | Aggregate token/s, serial → paired | Ratio, forward / reverse order | First token, first / second request (s), serial → paired | Mean / p95 inter-token (s), serial → paired |
|---|---:|---:|---|---|
| 224 / 288 | 2.184 → 2.490 (+14.0%) | 1.154× / 1.126× | 3.64 / 10.88 → 6.58 / 6.59 | .238 / .275 → .418 / .468 |
| 384 / 320 | 2.537 → 2.938 (+15.8%) | 1.152× / 1.165× | 3.21 / 9.42 → 5.45 / 5.46 | .203 / .225 → .362 / .399 |

The pair finished sooner, but mean completion **per request increased**:
10.84 → 12.85 s tight, 9.36 → 10.89 s wide. Serving the second request
earlier helps its queue wait; the first request waits longer and neither
lane has the single-request token cadence. Keep this off by default. A
useful next gate is to repeat on the seven previously unclocked adjacent
pairs from the frozen panel, keeping the first pair exploratory, and to
report the fraction of pairs benefiting at each cap. No external model
quality, multi-GPU throughput or production SLO conclusion follows.

WSL: `context32-v1/live-clock.xrrtTF`. For each budget build the same
worker for both arms and follow the qualification instructions above.
Launch independent periods with `run_granite_live_ready.py ... --period I
--qual QUALIFICATION_JSON_SHA`; only the enrolled executable, order and
registered arm are accepted. Seal scopes and idle receipts separately
in `clock.sha256`. Use `PYTHONPATH=src:scripts python scripts/audit_granite_live_clock.py
STUDY QUALIFICATION_JSON_SHA CLOCK_LEDGER_SHA` for offline replay.
[Clock and build pins](evidence/granite-live-clock.sha256).
