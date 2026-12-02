# Does a delayed expert refinement leave a KV trace in a full MoE?

The [Mistral result](MISTRAL_LIVE_DECODE_INTEGRITY.md) motivates the
question, not its answer. Granite has a 24-block MoE: each router
selects eight experts, with only the first two normally receiving W8
instead of W6. Keep those two concepts separate: never remove an
expert required by the router; defer only its optional precision.

## What the existing physical traces already establish

Replayed all four earlier native [self-fed extent workers](GRANITE_SELF_FEED.md).
Verified their pinned histories, routes, actual precision, prior cache
tier and every expert file/H2D receipt against the original HQRG frame
geometry (491,520 projection calls including warm-ups). Two waves of
eight measured prompts plus two excluded warm-ups per wave, the same
16 prompts at both budgets. Replay is CPU-only; **no new Granite
faulted model forward or GPU clock** in this study.

| Expert weights only, two consecutive decode positions 17–18 | Guest-file bytes | H2D bytes |
|---|---:|---:|
| Actual intact totals across all blocks, tight cap, range over 16 prompts | 462,815,232–527,695,872 | 481,198,080–499,089,408 |
| Actual intact totals, wide cap | 362,545,152–473,137,152 | 440,303,616–477,364,224 |
| Local traffic avoided by withholding W8 at one block, fixed calls | 1,835,008 | 1,572,864 |
| Optimistic floor on replaying two full healthy forwards, even if every W6 prefix were free | 44,040,192 | 37,748,736 |

The last two rows are **geometry, not measured counterfactual traffic**.
The original implementation retains at most W6 at either tier, never the
optional W8 suffix. The local charge is two tokens × two refined experts
× the combined W8-minus-W6 bytes of their two projections. A full
replay pays at least that suffix bill in each of 24 layers regardless
of which experts are chosen. Thus even ideal base caching cannot make a
full replay traffic-positive **solely to recoup the local saving** from
one gap. A changed early router could change other bills; this is not a
bound on end-to-end savings of every possible controller. It is not a
latency estimate, a physical NAND counter, or a claim about other layouts.

## Next physical test, before opening additional data

On WSL GPU 0 use the existing native 32-position model, wide cap first,
prompt-only greedy inputs, unchanged extent placement, GPU KV. Freeze
the first two measured prompts of the existing native self-fed panel;
run intact, block 0 gap and block 23 gap. In the gap arm, suppress the
final W6→W8 stage only for the two experts actually ranked first/second
at positions 17 and 18. Restore normal refinement at 19 and continue to
31. The loader must not read or upload those suffix bytes; check applied
depth and all eight selected IDs, both projections and actual native
file/H2D bytes. Preserve the usual fail-closed rule for corrupt selected
payloads. This is scheduled deferral, not a missing-file integrity test.

Require the intact rerun to reproduce its own sealed native score and
route bytes. Compare each arm's scores, router sets, rank order and
first different greedy ID starting from the same prefix. Distinguish
same-history KV effects from differences after a token branch; replay the
actually consumed IDs in a separate matched-input control if needed.
Do not assume the terminal layer will leave future **text** unchanged.
No timing promotion, WMT panel, held-out Granite data, or new download.

Replay: `PYTHONPATH=src:scripts python scripts/screen_granite_repair_floor.py
SELF_FEED_ROOT docs/evidence/granite-self-feed.sha256`.
Mac/WSL report SHA-256 `d907bd0276980c4f72e6fd5fdbfa8b2965ffe833c4d41b69171bf234a17a551a`;
source archive `2374e9384e259faa5c6ec56f47d45937598c977470a2081bfa1d53903d3e4dd8`.

## Physical result: same generated IDs, different future work

Completed on Windows/WSL2 GPU 0 only (RTX 4090, Windows driver 610.88,
CUDA toolkit 12.9.86, SM89, WSL ext4). The native full decoder used batch
one, 16 prompt IDs and 16 self-fed positions; two separate requests per
arm. KV and shared weights stayed on GPU; selected expert projection
extents were read on demand via the same W6-only placement. Limits:
384 MiB host cgroup, no swap; 320 MiB instrumented device allocations
(not total board usage). All three scopes passed the hardware checks;
all had the same 321,282,160-byte tracked GPU peak. No clock comparison
or physical SSD/NAND measurement. The two original warm-up requests are
not part of this experiment.

**Control.** The intact rerun reproduced the old wave's zero-based
requests 2 and 3: all 3,145,728 float32 score words, all 1,536 ordered
top-eight routes, and all 24,576 projection receipts, bit for bit.
The audit independently reconstructed cache tiers, requested and applied
depths, file extent calls, bytes, offsets, H2D charges and retained sizes
at every position for all three arms. Before position 17 all arms
matched. Neither intervention changed a greedy prediction on either
prompt by position 31, so intact already provides exactly the required
same-input control; no teacher-forced continuation was substituted.

| Deferred block | Prompt | Changed scores per step after restoration (of 49,152) | Later routes: reordered only / different members (of 312) | Full-request expert file Δ | Full-request H2D Δ |
|---|---:|---:|---:|---:|---:|
| 0 | A | 16,096–38,438 | 39 / 10 | +2,588,672 B | +2,260,992 B |
| 0 | B | 29,797–46,770 | 75 / 18 | +2,588,672 B | −5,406,720 B |
| 23 | A | 0 | 0 / 0 | −1,835,008 B | −1,572,864 B |
| 23 | B | 0 | 0 / 0 | −1,835,008 B | −1,572,864 B |

Positions 19–31 inclusive are the restoration window. Positive deltas
mean *more* expert traffic than intact over all 32 positions. File
bytes above count bytes returned by the actual expert extent reads.
The separate whole-worker Linux per-step read-counter deltas summed to
+2,584,576 / +2,588,672 B (early A/B) and −1,839,104 / −1,835,008 B
(late A/B). Neither counter identifies physical NAND bytes.

The two-step local suffix omission has the same geometry in both
layers: 1,835,008 file B and 1,572,864 H2D B **per prompt**, for the
same routed calls. In block 23 the scores changed during the gap but
returned bit for bit at position 19. In block 0, output differences
persisted through position 31 on identical token histories (final
maximum absolute differences 0.4375 / 0.34375). This is consistent
with a perturbation carried forward in later blocks' KV: the retained
expert cache changes traffic, not the precision returned. It is not
a direct per-layer KV tensor measurement. Most importantly for JIT
placement, downstream routing erased the early local file saving **on
both requests**. These are two development prompts, not evidence of
general language-quality preservation, latency gains, or superiority
over another runtime. No policy default changed.

Reproduction: on the existing WSL host use the same offline compiler
image as `scripts/build_granite_pair_wsl.sh` (the host shell itself
has no CMake), CUDA ON, context32 and attention32 ON, wide build. Run
`scripts/run_granite_gap.py ROOT NATIVE_STUDY STUDY EXE_SHA ARM`
for intact, early and late, in that order. Verify intact against the
archived wave first. If an arm consumes different IDs, also run
`matched-early` or `matched-late` before auditing. For offline replay:

```sh
PYTHONPATH=src:scripts python scripts/audit_granite_gap.py \
  STUDY ORIGINAL_SELF_FEED_ROOT FREQUENCY2_SLOTS EXE_SHA
```

The WSL and Mac audits produced byte-identical JSON; see the
[checksum ledger](evidence/granite-live-suffix-gap.sha256).
WSL directory: `granite-live-gap-v1` under the existing project
preflight root. Mac off-Git raw mirror: `build/granite-live-gap-evidence-v1`.

**Next replication, fixed before running it:** use the remaining 14
measured prompts of the *same development panel* in original order,
excluding warm-ups. Retain the same two layer interventions, positions,
cache map and wide cap. Report each prompt, the count of token branches,
same-input post-restoration score equality, and the distribution of
whole-request signed file and H2D changes. For branched requests, run
the intact worker on the actual consumed IDs. Do not pool away branches
or use this development panel to claim task accuracy. No new download,
held-out opening, or timing promotion.

### Why a local saving need not be a request saving

With this fixed 24-layer top-eight layout, the same number of expert
calls is made even if the IDs change. A W6 *parent* here means both
projections of one selected expert. It costs 1,474,560 file bytes on
a disk read and 1,277,952 H2D bytes when served from disk or RAM
(zero parent H2D on a GPU hit). Other W8 suffixes have a fixed
charge independent of ID and prior tier. Thus for either gap arm:

```text
change in expert file bytes = 1,474,560 × change in disk-served parent calls − 1,835,008
change in expert H2D bytes  = 1,277,952 × change in uploaded parent calls    − 1,572,864
```

One net additional W6 parent still leaves a small saving; **two net
additional parents reverse it** on that link. File and H2D need not
have the same sign. This is an accounting identity for the measured
layout and intervention, not an online method for predicting future
router decisions. `scripts/summarize_granite_gap.py` checks both
identities from the actual tier column and whole-request receipts.

## Replication on the other 14 development prompts

All seven pairs completed on GPU 0. The 14 intact requests matched
their own frozen native rows, before evaluating the two interventions.
Each intervention ran as a fresh prompt-only request. Eight early
requests branched across seven pairs; seven additional healthy workers
consumed both actual histories in their respective pair. Healthy
matched controls also had to reproduce the original scores, routes and
receipts up to the first different input. The whole study (including the
two-prompt pilot) used **31 disjoint worker scopes** on the same boot;
no independent evaluation set was opened.

| Result on replication prompts only | Block 0 gap | Block 23 gap |
|---|---:|---:|
| Different self-fed token sequence | 8 / 14 | 0 / 14 |
| Bit-exact post-restoration full score rows, same actual inputs | 0 / 182 | 182 / 182 |
| Changed expert membership / reordered only after restoration, same inputs (4,368 block decisions) | 165 / 549 | 0 / 0 |
| Whole-request expert file reads, lower / higher than free intact | 8 / 6 | 14 / 0 |
| Whole-request H2D, lower / higher than free intact | 8 / 6 | 14 / 0 |
| File delta, min / median / max in bytes | −96,206,848 / −1,835,008 / +80,740,352 | −1,835,008 throughout |
| H2D delta, min / median / max in bytes | −36,077,568 / −933,888 / +25,264,128 | −1,572,864 throughout |

Early results by original zero-based development prompt, excluding the
pilot (#0–1). A branch is the **first different input consumed**, one
position after the first different prediction. Deltas here are in KiB
against the free intact request. Every late row had no branch and
the same file/H2D deltas (−1,792 / −1,536 KiB).

| Prompt | First branch | Early file Δ KiB | Early H2D Δ KiB |
|---:|---:|---:|---:|
| 2 | 22 | −49,312 | −35,232 |
| 3 | — | −1,792 | −1,536 |
| 4 | — | −1,792 | −288 |
| 5 | 20 | +24,128 | +4,704 |
| 6 | 29 | +29,888 | +7,200 |
| 7 | — | −6,112 | −4,032 |
| 8 | 31 | +8,288 | −1,536 |
| 9 | — | +1,088 | −2,784 |
| 10 | 21 | −93,952 | +960 |
| 11 | — | −3,232 | −4,032 |
| 12 | 24 | +25,568 | +9,696 |
| 13 | 20 | +78,848 | +24,672 |
| 14 | — | −1,792 | +960 |
| 15 | 30 | −21,952 | −1,536 |

The early **increase on both pilot prompts was not universal**. Free
traffic is a deployment outcome that includes changes in the generated
text. Compared instead with healthy forwards on the *same* consumed
IDs, early file deltas spanned −6,258,688 to +9,961,472 B (9/14 lower);
H2D spanned −5,406,720 to +2,260,992 B (10/14 lower). The two-tier
accounting identities closed exactly on every free request. In the
late arm **all 28 score rows during the gap changed**, even though none
of their greedy continuations branched. Only the following 182 rows
were exact. Post-restoration recovery is therefore not proof that a
terminal refinement is free to discard.

**Decision.** Make depth and potential future routing costs explicit
in a deadline/fallback policy, but do not enable skipping by default.
Late deferral here saved just **0.0258–0.0281%** of whole-request
expert file reads. No clock or external quality win follows. Before
scaling up omissions or opening another panel, determine whether a
late suffix is actually waiting on I/O on the critical path under a
real deadline; a byte saving alone does not justify a latency trial.

Replay all requests: `scripts/summarize_granite_gap.py STUDY
ORIGINAL_SELF_FEED_ROOT FREQUENCY2_SLOTS EXE_SHA` with
`PYTHONPATH=src:scripts`; each replica is under `STUDY/pair1` through
`pair7`. The WSL and Mac summaries matched SHA-256
`2cb1ccad6907f98cc7f31ecc417bfbfdb42f58e9174115df8800bcd941010689`.
Final CPU suites: 1,566 tests on each host, 35 explicit skips on Mac,
26 on WSL. The native GPU data come from WSL only.
