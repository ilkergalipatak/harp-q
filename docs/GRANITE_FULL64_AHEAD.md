# Does selected expert read-ahead reduce ongoing latency at 64 positions?

Register before seeing longer outputs for the eight scored prompts. Reuse
the two warmups and **zero-based scored prompts 2–9** of the frozen 16-prompt
context32 panel, in that order. None of the eight was in the two-request
[64-position pilot](GRANITE_FULL64.md); their 32-position histories are known.
Generate fresh 64-position publisher-weight dynamic W6/W8 oracle records
for all ten, independently confirming their first 32 positions. Every real
request starts with 16 IDs, self-feeds 48 more, no EOS truncation. No new
assets. This is a systems workload, not a language-evaluation holdout.

GPU 0 only, WSL2/ext4, batch one, fixed certified paired reader and identical
worker executable within each budget. S = serial, A = stage the *next already
selected* expert in this layer. Host / tracked-device caps 224/288 and
384/320 MiB, zero swap. Qualify tight S,A then wide S,A. Require all 640
full-vocabulary rows, greedy choices, ordered routes, depths, tiers, actual
file ranges/H2D, same numerical and traffic identities within caps, and no
growth of tracked peak. For A demand measured submit == consume == independently
eligible nonfirst selected expert count at **every** step. At the first failed
qualification do not start clocks or substitute prompts. Preserve failures.

Only after a successful independent qualification replay run eight new
processes in a single boot, without overlap: tight SAAS, wide ASSA. Each
temporal repeat uses the same ordered sequence, cache reset per request;
exclude the first two requests and positions 0–15. Compare mean and p95
host monotonic decoder-step time (not TTFT or whole-client time), 384
continuation steps per period. Preregistered pass per cap: both pooled
A/S ratios ≤0.95, both adjacent mean ratios <1, ≥6/8 prompt mean wins.
Also report the paired 8-prompt-cluster one-sided 95% bootstrap upper mean
ratio (5,000 PCG64 draws, seed 620458), order-pair ratios, actual bytes,
tracked GPU and host peaks. Timing does not establish quality vs BF16,
total WDDM VRAM, physical NAND bandwidth or external speed superiority.

## Admission result: do not time this worker

All four fresh GPU-0/WSL2 workers ran to completion, without swap/OOM.
WSL2/ext4, driver 610.88, CUDA 12.9/SM89, G++12, PyTorch 2.7.1+cu126
reference. All **640/640** first argmaxes and consumed IDs agreed. However,
only **631/640** full score rows and **15,329/15,360** ordered eight-expert
layer routes matched that reference, identically in *all four* workers.
The entire native score, route and input histories were bit-identical
across both caps and modes; the physical I/O tapes were identical between
S and A within each cap.

Both warmups and seven of eight scored prompts had exact score rows.
Every differing row was at positions 55–63 of extended roster row 8
(zero-based; scored prompt 8 in the original 16-prompt panel). First
ordered route discrepancy: position 55, layer 9. Reference
`[17,21,20,8,22,27,24,16]`; native exchanged 22 and 27. Across the
31 differing layer decisions, 25 were order-only and six changed the
expert set. A correct greedy token can hide a routing error.

| Cap (host / tracked GPU MiB) | Decoder calls scored per arm | Guest expert file / H2D bytes (continuation only) | Eligible staged and consumed in A | Tracked GPU peak (B) |
|---|---:|---:|---:|---:|
| 224/288 | 384 | 95,637,602,304 / 94,025,809,920 | 55,987 | 292,184,176 |
| 384/320 | 384 | 80,583,819,264 / 88,266,080,256 | 49,141 | 322,855,024 |

The trace matched the independently reconstructed bill for the **actual
native route**, not always the reference route. Peak host: 234,881,024 B
in both tight arms; wide S/A 386,035,712 / 389,128,192 B. No speculative
non-selected read or additional tracked GPU allocation explained the
numerical defect. **Zero clock periods**; no latency result at 64 here.
This limits generalization; it does not invalidate the two earlier exact
requests or the separately qualified 32-position clocks.

## First cause and prospective repair protocol

Debug GPU 0 with roster rows 7 (control) and 8 (failure). Replaying the
old binary reproduced the sealed score, route and actual I/O slices; the
instrumented publisher model reproduced all 128 oracle rows and routes.
At position 55 all sampled boundaries through layer 5's pre-MoE residual
and normalized expert input were exact. Entering layer 6, 170/1,024 BF16
channels differed. That precedes the first different route (layer 9).
With layer 5's identical input, residual, eight selected IDs, expert outputs
and accumulation order fixed, replace only the gate weights. Sequential
FP32 summation gives expert 12 BF16 gate word 15807 and reproduces all
1,024 old native channels. A stride-4,2,1 sum gives 15806 and reproduces
all 1,024 publisher channels. The other seven gates are unchanged.
This identifies this first causal event, not every possible later failure.

Before running a repaired model: change only the denominator reduction of
the opt-in 64-position worker. Freeze both previously admitted oracles.
First run tight S/A, wide S/A on the **same ten** archived requests; apply
the original score, ordered-route, bill, memory and eligibility gates with
no tolerances or changed prompts. The two original pilot requests are a
separate regression check. Before making a generalization or timing claim
require the remaining six scored prompts (indices 10–15, not yet observed
at 64 positions) to qualify as well. No latency clocks on a failed gate.
The eight-prompt clock contrasts and thresholds above remain unchanged.

Confirmation order, fixed before the new reference run: the same two
warmups, original scored prompts 0 and 1 (their complete 64-position oracle
must reproduce the independent pilot), then scored prompts 10–15. All six
are previously unobserved at 64, but not new at 32. Repeat the same four
admissions without clocks; additionally require the two repeated warmup
oracle histories to match their original 64-position captures. Use the
same compiled executables as the ten-request regression run. A passing
confirmation does not change the roster for the separately registered clocks.

Reproduce the original negative result using the [pinned manifest](evidence/granite-full64-ahead.sha256):
run `scripts/audit_granite_full64_ahead.py STUDY COMMON_SHA QUAL_SHA` and
`scripts/granite_long_boundary.py STUDY STUDY/boundary-v2 --audit PERIOD_SHA`
with `PYTHONPATH=src:scripts`. Both return the identical archived WSL JSON
on independent Mac replay. The small `gate-cause.json` came from a separate
GPU-only intervention after the portable archive was sealed (it is not in
that tarball). `scripts/granite_gate_cause.py STUDY` reproduces it on GPU 0
with the locally pinned publisher assets and the 6-GiB oracle scope.

## Same-roster repair: all four admissions pass

Worker `77d45fc`, WSL `context32-v1/full64-gate8-repair-v1`. Reused
the original oracle bytes, 16-ID prompts and slot maps, without generating
a replacement reference. Same host, device, precision, context, batch
and budgets as above. Each of tight S/A and wide S/A independently matched
640/640 complete score rows (31,457,280 values per worker), 640/640 greedy
predictions and fed IDs, and 15,360/15,360 ordered eight-expert decisions.
The per-step I/O replay accepted the actual selected expert, depth, tier
and transfer; no unselected expert was read. All 384 scored continuation
steps per arm were included in the traffic counts below.

| Host / tracked GPU cap (MiB) | Paired direct reads | Expert file / H2D bytes, identical S/A | A staged = consumed | Host peak S / A (B) | Tracked GPU peak, S = A (B) |
|---|---:|---:|---:|---:|---:|
| 224 / 288 | 64,042 | 95,639,076,864 / 94,028,365,824 | 55,988 | 234,881,024 / 234,881,024 | 292,184,176 |
| 384 / 320 | 56,315 | 80,585,293,824 / 88,268,636,160 | 49,142 | 386,318,336 / 389,779,456 | 322,855,024 |

The repair changed the oracle-mismatched file bill by **one additional
direct read** over the scored continuation at each cap, even though every
greedy token was unchanged. The earlier failing traffic is not the
corrected reference traffic. This is an on-demand expert test with a
resident shared bank and device KV, **not** lower PPL, an external-runtime
comparison, or a latency measurement. [Repair pins](evidence/granite-gate8-repair.sha256).
Independent Mac replay checked every archived file hash and reproduced the
WSL four-arm qualification JSON byte-for-byte; it did not execute the model.

## Independent six-long-request confirmation: all four admissions pass

WSL `context32-v1/full64-gate8-confirm-v1`, roster `563be30`, same
executables as above (no rebuild). The publisher replay matched every
position of the four earlier full-length controls and every available
32-position prefix for the remaining six. Each of the four new native
workers again passed **640/640** full score rows, fed IDs and greedy choices,
**15,360/15,360** ordered layer decisions, and the per-step selected-packet
and memory checks. Counting each unique prompt once across the two studies:
**18 distinct 64-position requests** (two warmups + all 16 scored prompts),
1,152 full score rows and 27,648 ordered layer routes *per cap and mode*,
not 80 independent requests. No active KV on disk or new model download.

| Host / tracked GPU cap (MiB) | Paired reads, scored continuation | Expert file / H2D bytes, identical S/A | A staged = consumed | Host peak S / A (B) | Tracked GPU peak S = A (B) |
|---|---:|---:|---:|---:|---:|
| 224 / 288 | 64,080 | 95,490,146,304 / 94,093,541,376 | 55,957 | 234,881,024 / 234,881,024 | 292,184,176 |
| 384 / 320 | 56,456 | 80,669,343,744 / 87,904,419,840 | 49,261 | 388,325,376 / 388,984,832 | 322,855,024 |

These are independent numerical/traffic admissions, not measured latency
contrasts. The clock preflight replays both receipts and verifies the two
executable hashes across panels. With [confirmation pins](evidence/granite-gate8-confirm.sha256):
`scripts/admit_granite_gate8_clock.py REGRESSION RESULT_MANIFEST_SHA CONFIRMATION RESULT_MANIFEST_SHA`.

Full WSL regression: the first harness kept an outer GPU lock during the
suite and 14 device tests correctly refused to run. No clock was admitted.
The rerun released the idle-check lock before invoking the unchanged tests
(which keep their own GPU guards): **1,245/1,245 passed**, no skips. The
two-cohort admission reproduced both reports; eight separate clocks started
in WSL unit `harpq-granite-gate8-clock-r2`. No timing verdict at admission.

Secondary diagnostic fixed while periods were running, **before examining
any period timings**, not part of the original primary gate. Separate the
48 scored continuation inputs into positions 16–31, 32–47 and 48–63
(zero based). Show all three, both caps, both adjacent-order mean ratios,
pooled mean and p95 A/S and strict prompt wins. Check that equal-duration
position bins have equal sample counts and their mean times reconstruct
the primary arms. Describe a gain as present in all thirds only if both
adjacent mean ratios and the pooled p95 ratio are below one in each third
at both budgets. No causal interpretation of position (routes and histories
change too), no extrapolation beyond position 63, and no rescue of a failed
primary criterion.

## Eight counterbalanced clocks: both 64-position latency gates passed

On the WSL2/ext4 RTX 4090 above, eight fresh processes finished in one
boot. The numbers below are milliseconds per ongoing host-observed decoder
step, not time to the first token. Within each cap/mode there were two
periods of eight scored prompts × 48 steps after two excluded warmups.
The paired uncertainty resamples **eight prompts**, not 3,072 independent texts.

| Host / tracked GPU cap (MiB) | Mean serial → ahead (ms) | p95 serial → ahead (ms) | Adjacent mean A/S, both orders | Upper 95% paired mean A/S | Prompt wins |
|---|---:|---:|---:|---:|---:|
| 224 / 288 | 253.74 → 190.45 (−24.94%) | 276.18 → 202.71 (−26.60%) | 0.7509 / 0.7502 | 0.7524 | 8/8 |
| 384 / 320 | 222.87 → 174.93 (−21.51%) | 247.69 → 186.77 (−24.59%) | 0.7884 / 0.7814 | 0.7886 | 8/8 |

Each period reproduced 640/640 full score rows and 15,360/15,360 ordered
layer routes, the same eligible submissions/consumptions and the exact
per-cap continuation read counts, file/H2D bytes and tracked GPU peaks in
the **same-roster repair** table. Tight host peak was 234,881,024 B in
all four periods; wide peaks were 386,330,624–389,103,616 B across the
four. Advance only the next expert already selected by the current layer;
this is a reduction in exposed waiting, **not** a reduction in SSD bytes
or total WDDM memory. Shared weights stay resident and active KV stays on GPU.

The secondary position split also passed. Each cell has 256 observations
per mode, and all eight prompt means improved in each cell.

| Continuation input position | Tight mean / p95 A/S | Tight adjacent mean A/S | Wide mean / p95 A/S | Wide adjacent mean A/S |
|---|---:|---:|---:|---:|
| 16–31 | 0.750 / 0.738 | 0.754 / 0.745 | 0.786 / 0.759 | 0.788 / 0.784 |
| 32–47 | 0.750 / 0.735 | 0.748 / 0.751 | 0.777 / 0.741 | 0.778 / 0.775 |
| 48–63 | 0.752 / 0.728 | 0.751 / 0.754 | 0.792 / 0.769 | 0.798 / 0.785 |

Use the [clock digests](evidence/granite-full64-clock.sha256) with
`scripts/audit_granite_full64_ahead.py STUDY COMMON_SHA QUAL_SHA --clock CLOCK_SHA`
and `scripts/granite_long_clock_thirds.py STUDY CLOCK_RESULT_MANIFEST_SHA`.
Mac checked the archive contents and independently reproduced both WSL JSON
reports byte-for-byte. No model or GPU clock was run on Mac. This is an
internal serial/overlap comparison on a fixed short workload, not a BF16
quality test, an external-engine comparison or a result beyond position 63.
