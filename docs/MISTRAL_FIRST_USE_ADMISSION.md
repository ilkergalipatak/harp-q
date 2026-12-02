# Mistral: buy refinement on the first forward that actually uses it

The preceding [bulk-admission study](MISTRAL_STATIC_LANE_TWIN.md#live-result-quicker-requests-worse-tail-at-admission)
localized all four slowest HARP-Q decode steps to the 0 → 210 MiB transition.
This experiment changes **when verified bytes enter packed GPU cache**. It does
not change the bank, quantizer, precision schedule, layer map, token histories,
graph arithmetic, or amount of packed GPU memory available to either arm.

On HARP-Q, an even-layer group first reads **and authenticates** the parent
and middle together. Only after that succeeds can it read/authenticate the
terminal and retain it on GPU. Ready is set only after a successful copy
is issued on the compute stream. Subsequent forwards still read both
ancestors. On the exact-weight twin, the same first-use rule applies to
its predetermined 50 groups. Neither allocates device storage at low
budget. On release the packed buffer is dropped; a new admission starts
with an empty ready set. The active KV never leaves GPU for inference.

| Charged first high forward | HARP-Q | Exact-weight twin |
|---|---:|---:|
| Direct guest reads (MiB) | 1,806 | 1,806 |
| Direct calls | 672 | 448 |
| Groups made resident | 224 terminals | 50 whole groups |
| End-of-forward packed cache (MiB) | 210 | 210 |

Controls on the same physical WSL2 GPU 0, same source guards, deterministic
FP32, 4 GiB no-swap host scope, 16 GiB allocator limit, no downloads:

- **Repeat:** four original histories, rows 0–3, warmup 4. Prefill 16,
  decode 1–2 low, 3–6 high, 7–8 low. Compare every score and KV digest
  not only across arms but also to the sealed bulk implementation.
- **Constant high:** same worker, rows and nine forwards; acquisition in
  the prefill is charged. Nothing is dropped between the nine forwards.
  End-of-request teardown is not a decode transition. Besides cross-arm
  score and KV equality, require exact score hashes vs the sealed fixed
  policy. This tests whether the live-worker clock reproduces fixed
  arm ordering; do not explain a clock discrepancy with traffic alone.
- **Fresh timing:** the same low/high/low schedule on calibration rows
  16–19, warmup 20; these are new to this matched clock, **not** a held-out
  language corpus. Neither policy uses row identity. All three panels
  use four separate processes in AB/BA order. Each scored row runs once
  per arm, not four times. Warmups are audited but not timed samples.

In each dynamic panel the expected full-request guest reads are 14,574
vs 15,624 MiB; 4,256 vs 3,882 calls. The first-use change predicts
798 MiB less per request than **bulk HARP**, but no reduction relative
to bulk twin on its own path. Bytes are direct reads in the guest, not
hardware NAND traffic. Inherit the original gate: >5% lower median
nine-forward request, ≥3/4 prompt wins, and non-worse pooled decode p95.
Both dynamic panels must pass for a replicated short adaptive-clock
result; it is neither an external serving-engine comparison nor a
measurement of mixed-history language quality.

Replay: use the environments and artifacts from the preceding study.
From separate working directories run `scripts/clock_twin_live.py --panel
PANEL run ARM BLOCK` in order `paired 0, twin 0, twin 1, paired 1`,
then `--panel PANEL audit` (`PANEL=repeat|constant|fresh`).
The original WSL receipts and historical comparisons are under
`paired.Ux1VDl/twin.ls01Rt/first-use.OqpVyS/`.

### Separate development language gate

Use **all 64** calibration A histories, no reserve or previously spent
confirmation panel. In eight batches of eight, actually retain mixed-history
KV and score the next observed ID at positions 15–23 inclusive (targets at
16–24): 576 predictions. Do not splice low/high static NLLs. Exact
cross-arm logits and full KV hashes, matched per-history NLLs, initial low
agreement with the independent all-middle graph and direct read bills are
required. Use the original external native Q4 raw vocabulary logits and
static-three, all-middle and all-high compact references on precisely those
nine targets. This is a quality probe, not an eight-request latency result.
Paired bootstrap 10,000 whole histories, seed 620741; require both
32-history halves and the one-sided 95% upper PPL difference to be ≤+1%
vs Q4 and <0% vs static-three. Failure means no independent confirmation
for this schedule; do not retry with different windows until it passes.

## Repeat result: the transition no longer sets a three-second tail

Both arms read 1,806 MiB on the first high forward. Relative to bulk
HARP, first-use HARP eliminated 798 MiB/448 direct calls **per request**.
The twin did not reduce its own total or call count. Across all four
original prompts the HARP first-high forward median was 1,945.76 ms
(bulk 3,120.28); the twin was 2,472.13 ms (bulk 2,475.85). Read, copy,
validation and immediate use are now inside the *forward*, not the
pre-forward switch. The 6.47 ms median HARP switch is allocation and
synchronization, **not** a 6.47 ms refill of 210 MiB.

HARP / twin: median charged request 15.101 / 21.403 s (−29.45%, 4/4);
pooled decode p95 2,046.61 / 2,551.46 ms (−19.79%). Four requests per
arm, 32 measured decode intervals per arm. All 54 logit and full KV
hash pairs match the preceding bulk clock, as well as each other. Both
actually reserve 13,798 → 14,008 → 13,798 MiB at steps 2/3/7. This is
**not** a 210 MiB full-model GPU budget: 227 shared graph tensors remain
resident. No claim about NAND bytes, a new device, or power use.

## Fresh timing and constant-high results

| 4 measured requests/panel | Request median, HARP / twin (s) | Decode p95, HARP / twin (ms) | HARP request wins |
|---|---:|---:|---:|
| Repeat 0 → 210 → 0 | 15.101 / 21.403 | 2,046.61 / 2,551.46 | 4/4 |
| Fresh 0 → 210 → 0 | 15.292 / 18.997 | 2,089.69 / 2,419.85 | 3/4 |
| Constant high; first prefill pays for the fill | 13.413 / 19.413 | 1,501.99 / 2,204.49 | 3/4 |

Fresh: −19.50% median charged request, −13.64% decode p95. Individual
HARP requests 15.065, 15.137, 15.521, 15.448 s; twin 21.009, 20.916,
17.078, **13.889** s. The last history loses. Both dynamic panels met the
original gate. Each panel matched 54 full-vocabulary and live-KV digest
pairs, including warmup; all 12 workers had distinct scopes. The largest
PyTorch reserved peak was 14,734,589,952 B, host cgroup 1,082,605,568 B.

**What the comparison cannot attribute:** constant-high has **equal guest
bytes** (14,574 MiB/request) and still favors HARP here (−30.91%;
3/4), whereas the earlier prefilled fixed worker had near-tied warm
decode medians. In the constant panel the twin needs 3,632 calls vs
HARP's 4,256. All 54 constant score hashes agree with the original
fixed clock; its KV hashes match across both live workers. On matched
rows 0–3 the diagnostic ratio (HARP/twin dynamic request time) /
(HARP/twin constant request time) minus 1 is +0.03%, −31.36%, +4.68%,
+3.89%. There is **no consistent extra relative speed gain from switching**
on those four histories. Source layout, implementation and machine
variability remain possible effects; these clocks do not separate them.
What *is* replicated: both dynamic routes deliver identical outputs at
the same point in their KV histories, and HARP's eager-transition penalty
falls when its ancestors are no longer reread. Keep cold model open, sustained
service, and comparisons to llama.cpp outside this claim.

The actual native Q4_K_M GGUF is **4,368,439,488 B** (4.07 GiB), well
below this experiment's 16 GiB PyTorch ceiling and the board's 24 GiB.
This pair is deliberately forced to stream on a matched graph. It is a
mechanism comparison, **not** an argument for streaming this particular
7B checkpoint instead of keeping native Q4 resident on this board. A
deployment claim needs a best available resident/offloaded external
engine at the same *total* host and device caps, including a budget where
the quantized model cannot all fit, not just the 210 MiB projection quota.

## Mixed-history language result: failed the external Q4 gate

Exactly 64 calibration histories × nine scored predictions. HARP and
the twin agreed on all 576 observed-token losses and on all 72 batches
of full-vocabulary scores and complete live KV tensors. Under their
separate 4 GiB/no-swap scopes both peaked at 14,799,601,664 B reserved
device; host peaks 1,082,654,720 / 1,085,026,304 B. All 576 native Q4
reference losses were independently rebuilt from the two pinned raw
vocabulary-logit files within 1e-12. No new data or weights.

| Comparator on these same 576 targets | PPL | Mixed minus comparator | One-sided 95% upper | First / second half |
|---|---:|---:|---:|---:|
| HARP first-use mixed (twin identical) | **19.58172** | — | — | — |
| External native Q4_K_M | 19.28420 | **+1.543%** | **+2.883%** | +0.275% / +2.827% |
| Fixed three-bit | 19.91562 | **−1.677%** | **−0.065%** | −2.361% / −0.987% |
| Fixed high (even-layer terminal) | 19.45175 | +0.668% | +1.410% | −0.233% / +1.577% |
| All-middle | 19.58642 | −0.024% | +0.501% | −0.301% / +0.254% |

The short dynamic clock **replicated against the twin, but joint external
quality–memory–latency success did not**. On the same short targets even
the constant-high reference has an upper difference of +1.963% vs Q4
(point +0.869%). This is not a contradiction of the older fixed,
47-target-per-history experiment on other windows. Do not pool those PPLs,
open the publication reserve, or tune the same nine positions to pass.

**Next diagnostic:** on the calibration histories, at the *same* first
high token, keep current weights, input IDs and immediate read budget
fixed and vary only the preceding KV history (low vs high). Include a
same-batch, same-worker high-history control; do not splice logits or
interpret identical past token IDs as identical KV. Separately charge
the cost to produce either history. This distinguishes inherited
prefill error from the current weight approximation before choosing a
new policy. No independent quality promotion for this failed schedule
and no Marian/Granite generalization from this result.

For the quality replay use `scripts/score_first_use_language.py paired`
and `twin` in separate GPU scopes and a fresh common working directory.
Run `scripts/audit_first_use_language.py --help` for the four pinned
comparator directories and the input required by the independent audit.
The private original auditor initially failed on a missing Python import;
only its imports were repaired, and neither GPU job nor its receipts were
regenerated. [Clock, worker and quality-audit identities](evidence/mistral-first-use-admission.sha256).
