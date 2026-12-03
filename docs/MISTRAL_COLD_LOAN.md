# Mistral: borrow one same-layer scratch for cold prefill

The [prior current-graph observation](MISTRAL_PREFILL_OWNERSHIP.md)
qualified all 32 target consumers on both measured histories, but did not
force a single read to occur earlier. This trial actually moves the
read. Do not subtract an estimated coverage from an earlier latency.

The incumbent E is called **base** here. All three arms keep its early
terminal tickets, normal decode loans, default glibc, full hybrid
Mistral-7B-v0.1, FP32/TF32 off, batch one, on WSL2/ext4 and RTX 4090
GPU 0 (driver 610.88; torch 2.7.1+cu126). Cgroup high/max 1,472/1,536
MiB, no swap, 2,560 MiB sampled board. No new weight, text, device or
quality sample. Each process warms on row 4 and measures two distinct
histories. Reset request-local GPU/host caches; retain active KV on GPU.

For serial and early only, reuse the decode worker pool and the existing
aligned common-file scratch **during the first forward only**. After
authenticating the first base group in each current layer, reserve that
layer's already-required down extent. Serial submits at demand; early
can immediately issue its original O_DIRECT read and SHA verification.
No extra worker, packed allocation, cache budget or next-layer read.
Host fills still own immutable bytes; GPU fills retain the original
packed tensor. Fence the actual expansion before releasing scratch.
Remove hooks before decode. Consumer edge and output readbacks are
diagnostics, never timed. Base takes the existing E path without these
prefill loans. Numerical endpoints are unchanged.

## Admission before timing

The real-file CPU gate includes healthy reads plus short reads, damaged
in-memory bytes, stale generation, intervening use, foreign storage
and wrong release, for each mode. The pack is read-only. In the GPU
witness require every ordered generation, extent, SHA identity, actual
tier, packed edge readback and two expanded FP32 words, and join to
the real H2D/expand/post-consumer readback before next scratch use.
Compare guest/H2D bills, all score and active-KV identities, and
decode loan/terminal traversal against the frozen incumbent. Two
distinct live scopes; no late reallocations or cgroup high/max events.
Witness counts: 32/32 started early for each E prefill, zero for S.

Both arms passed all checks. All 14 real-file cases behaved as expected;
both physical arms had 64/64 verified down chains and 52,876,541,952
H2D B over 18 measured forwards. Sampled board 2,552 MiB; serial /
early peak charged host 1,531,506,688 / 1,534,169,088 B. No high/max
events. In E, 25/32 and 26/32 extents were fully checked by demand.
Time waiting at demand (sum across one prefill) fell from 717.70 /
716.45 ms in S to 4.30 / 2.96 ms in E, despite the reads and checks
themselves taking slightly longer. Those are **instrumented** clocks:
they do not prove request savings.

## Registered timing decision

12 fresh uninstrumented processes, same four two-history blocks and
counterbalanced B/S/E order as the predecessor. Nine aligned forwards:
16-token prefill plus eight single-token teacher-forced decodes.
Require >5% shorter median sum, ≥6/8 paired wins and non-worse pooled
decode p95 at the same enforced budgets **against each** internal
control. Separate the paired prefill and summed decode deltas; decode
is a negative control. Report leave-one-block-out sensitivity and do
not treat 64 steps as independent requests. Only two internal passes
open a fresh native panel at default glibc: llama.cpp b6000 Q4_K_M,
14/33 layers on GPU, 8 CPU threads, cold-verified private file, same
eight histories. Same decision thresholds; the two engines must match
their own full-score archives, not each other.

**Independent comparator check, registered before opening internal
clocks.** The original 14-layer control is fixed, not proved optimal.
From the locally sealed Q4_K/Q6_K inventory
(`046f0355f5fc84ffbdc0cc7ce8c21fa39d60f7fa8471034b618390a62046432b`),
the final 14 layers contain 1,847,328,768 packed projection bytes. The
next additional layer (block 17) is 122,683,392 B = 117 MiB. The
previous native board peak left 190 MiB below the 2,560 MiB ceiling.
This does **not** count KV, workspace, allocator or context changes.
If a native win is registered, price a 15-layer control on a non-panel
warmup input **using only resource admission, not speed** before any
claim about optimal native placement. Keep the original comparison;
require a separately frozen, disjoint paired replication with the
stronger setting if it fits. Use a genuinely different enforced
budget before advancing the publication or cross-family claim. An
earlier [4 GiB host result](MISTRAL_WHOLE_STREAM.md) favored native
heavily under different settings; this tight envelope cannot stand in
for normal unconstrained serving.

## Actual result: faster prefill, strict end-to-end promotion rejected

All 12 independent scopes qualified. The three paths returned their
original full-vocabulary scores and active KV, and each read exactly
23,234,347,008 guest bytes in 5,888 direct calls per measured request.
Sampled peaks were 2,538 MiB on all three; no high/max events. The IO
counter is not physical NAND traffic. Median request below is the sum
of nine forwards, **not** process-launch-to-text or free generation.

| Path | Median prefill (ms) | Median request (s) | Decode median / p95 (ms) | Peak host (B) |
|---|---:|---:|---:|---:|
| Base: incumbent E | 2,360.29 | 11.315 | 1,126.67 / **1,164.71** | 1,501,249,536 |
| Cold loan at demand | 2,407.94 | 11.413 | 1,131.70 / 1,178.31 | 1,499,590,656 |
| Cold loan early | **1,844.60** | **10.720** | **1,117.95** / 1,168.18 | 1,500,852,224 |

Early won all eight requests against **each** control. Against at-demand
the median request reduction was 6.07%, p95 −0.86%: passed. Against
base it was 5.25% **but p95 rose 3.475 ms (+0.298%)**: failed. The
strict two-control gate stands. No native run, 15-layer challenge,
publication-quality reserve, cross-family promotion or new default.
Do not compare 10.720 s to a native clock from another experiment.

Against base, the paired mean saving of 573.30 ms came from 533.69 ms
in prefill and 39.61 ms summed over eight decodes. Median prefill fell
**21.85%**. Against serial the corresponding components were 575.13
and 90.21 ms. Decode wins 41/64 vs base, 45/64 vs serial; the decode
graph was restored, so don't attribute this spread to prefetched
decode bytes. All four leave-one-process-block-out median request
reductions remained above 5% vs base (5.009–5.513%); the descriptive
whole-block resampling range was [−5.62%, −4.75%]. Neither changes the
registered p95 veto.

The instrumented prefill records show what was overlapped, not just
when the worker started. Of the early read/check service, 387.67 /
393.34 ms coincided with other group proofs, including 32.29 / 72.00
ms that also coincided with device work. Device-only overlap 81.90 /
82.62 ms. The remaining 263.19 / 255.30 ms overlapped neither observed
class; those intervals may contain other foreground work. Serial had
zero group-proof overlap. Do not add these times to the timing gain.

**Post-decision diagnostic, not an equivalence test.** The pooled p95
on 64 decodes interpolates the 60th and 61st order statistics. In
early these were (history 41, step 1) and (45, 6); in base (43, 3)
and (46, 8). Omitting each two-history block in turn gave p95 deltas
+7.57, +4.54, −1.87 and −1.91 ms. Earlier two fresh runs of the
unchanged incumbent on the same histories differed by +7.77 ms.
This shows sensitivity to the sample; it **does not** prove that this
regression is noise. Never change a veto or rerun these inputs to
obtain a pass.

## One independent confirmation, frozen without scores

Keep the candidate and all memory/cache budgets fixed. Rows 48–63 of
the same calibration bank are timing-new to this experiment, not a
new language corpus. Every 16-token prefix and 25-token effective
history is distinct from all other selected rows and rows 0–47.
No publication reserve or score file was opened for the freeze.
Eight blocks of two inputs, three arms, two separately evaluated
periods, reversed block and within-block order in period two: 48 process
cells registered, **none run yet**. Input/order receipt
`6ead918c9b4a27aad639c333399c0f1c2997129c80e8a8031e6a7d7a637d7a14`.

First qualify numerical and physical execution on the new inputs;
all paired full scores/KV, read/H2D bills, no-swap and board caps must
hold. Freeze two separate questions now. A *prefill-specific* replication
requires >15% smaller median prefill, ≥12/16 wins, positive median
saving in each eight-history half vs both controls in **each period**.
A *whole-request* replication separately requires >5% smaller median
nine-forward sum, ≥12/16 paired wins and non-worse pooled decode p95
against both controls in **each period**. No pooling periods to rescue a
failure; no replacement histories, threshold change or tuning on
these 16. Report the first panel's failure alongside any confirmation.
Even a prefill-specific pass alone does not open a native comparison.

Follow-up: the [new panel's first qualification failed](MISTRAL_COLD_CONFIRMATION.md)
before any registered clock. Its partial incumbent vectors are not new precision scores.

## Reproduce

Create a new private child beneath the accepted `cold-out.r8dV25`
leaf with the parent `PC` environment from the default-ticket study.
Stage the flat files listed in the [49 evidence identities](evidence/mistral-cold-loan.sha256).
Execute `bash launch_cold_loan.sh witness`, then `qualify`, then
`clock` only with accepted witnesses. Run `bash finish_cold_loan.sh
phases`; on the observed failure, skip `external`, then run `summary`
and `replay`. Use `bash diagnose_cold_loan.sh coverage` and `replay`.
Run the tail and freeze scripts with the pinned study interpreter and
use shell noclobber for `tail.json` and `inputs.json`. Their outputs,
the main audit and coverage all replayed byte-for-byte on the WSL
host. Original leaf `cold-out.r8dV25/first-loan.s12imq`. GPU 0 idle
afterward (0 MiB / 0%). Mac: 1,919 Python tests discovered (38 explicit
platform/dependency skips), 15 native tests ran and 20 platform cases
explicitly skipped; demo passed. WSL also passed both targeted cold
loan/overlap tests; no Mac timing is used here.
