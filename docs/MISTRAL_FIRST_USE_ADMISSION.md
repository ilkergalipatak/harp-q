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
