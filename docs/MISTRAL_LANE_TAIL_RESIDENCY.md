# Holding a bounded terminal prefix on GPU: a distinct operating point

Freeze before scoring. No new mask fit or text. Keep the HQLAN001 learned
middle everywhere. For even-numbered layers only (0,2,…,30), also restore
exact native Q4 using their terminal packets. Hold those packed low bits in
an actual **210 MiB device allocation** across the full graph, not FP32
weights. All layers still require checked, streamed parents and middles.
Odd layers never request terminal payload. No rotation or search on A.
This is a new cache budget, not a win at the old zero-slot operating point.

Cold fill must read and authenticate the even parent and middle ancestors
and their terminal packets before committing the terminal bits to cache;
charge this work separately. Then close the terminal file. During the
quality graph each of the 32 layers must fetch its own parent and middle
and read zero further terminal bytes. Charge on-disk index/catalog and
transient dequantization scratch separately from the 210 MiB cache.
For even layers require every expanded GPU matrix hash to match direct
GGUF Q4 decoding; for odd layers require the frozen learned-middle oracle.
Check the other 227 tensors against the unchanged reference.

Primary quality screen: preregister the existing calibration A only,
64 histories × 47 observed suffixes, same external native Q4. Reuse
the whole-history paired bootstrap (10,000 draws, seed 620735). Require
both history halves and the one-sided 95% upper bound ≤+1% vs Q4 and
strictly below 0% vs the static SQ3A0001 arm. Report the original
zero-slot HQLAN001 side by side, not as a resource-matched competitor.
Even a pass is not independent confirmation or a latency result. The
full terminal bank still exists on disk. A static mixed-precision model
encoding these exact per-layer weights would have identical quality.
No performance claim without an actual equal-cache, matched-token clock
against strong static controls. Do not reopen spent confirmations.

### Independent screen contract, after the calibration pass

Freeze this candidate before seeing new scores. Use a single draw of 256
nonoverlapping 65-token training-source windows, stratified seed 620739,
excluding all previously sealed spans, including the two spent 256-window
confirmations (use their offsets/identities, not their scores). Do not
draw from the publication reserve. Split by row modulo four into groups of
64, use only the first 64 input tokens and score 47 observed suffixes per
history. No second draw, expanded sample or tuning on a miss.
Primary comparator: pinned native llama.cpp Q4. Secondary: exact same
fixed static 3-bit matrices as calibration. Repeat the real 210 MiB cold
cache fill separately for each candidate group, with the same packet and
GPU matrix audits. Fresh 4 GiB/no-swap scopes for all 12 scoring runs.
Reinterleave original history order before halves and paired resampling;
10,000 bootstrap draws of 256 whole histories, seed 620740. Require both
halves and one-sided 95% upper ≤+1% vs Q4 and <0% vs static three-bit.
This is a quality gate, not a throughput comparison, distinct corpus
generalization, or permission to open a spent panel again.

## Calibration result

The even-layer GPU terminal tensors occupied exactly 220,200,960 B.
Cold fill read 560 MiB of parent, 238 MiB of middle and 210 MiB of
terminal, **1,008 MiB total**. The terminal FD was closed before model
scoring. The full 64×64 layer-major quality pass read 1,120 MiB of
parent, 476 MiB of middle, zero terminal; every 8-packet preadv matched
the WSL guest read counter. This particular scoring pass handles a whole
panel, not a token latency or per-token measurement. The separate tail
index occupies 243,712 B; no saving on cold deployment size is claimed.
All 32 even gate/up matrix hashes matched direct GGUF Q4 decoding, all
32 odd hashes matched the learned-middle oracle, all 227 other tensors
matched. Cold fill and graph shared a 4 GiB/no-swap host scope (peak
3,416,211,456 B). Torch reserved peak 3,498,049,536 B during this
layer-streamed quality pass, not total board usage or a serving peak.
The tail cache holds only the even layers' 1,792 terminal packets; it
does not contain activations, KV or decoded FP32 expert/FFN weights.
Hardware: WSL2/ext4, one RTX 4090 (GPU 0), driver 610.88, PyTorch
2.7.1+cu126, deterministic FP32 with TF32 off. This panel is untimed
and uses no KV. The native reference and static arms are quality controls,
not equal-cache serving baselines.

| Calibration A | PPL |
|---|---:|
| External native Q4 | 11.80235 |
| 210 MiB resident terminal | 11.82087 |
| Zero-slot learned middle | 11.86265 |
| Static three-bit | 11.94913 |

Resident vs Q4: point +0.157%, one-sided 95% upper **+0.667%**, halves
+0.557% / −0.241%. Versus static three-bit: −1.073%, upper −0.480%,
halves −0.464% / −1.679%. Passed the calibration screen. Against the
zero-slot middle, the −0.352% point does **not** establish superiority:
upper +0.079% and first half +0.190%. These two memory budgets differ.
Do not apply the [zero-slot clock](MISTRAL_LANE_DECODE_CLOCK.md) to the
resident policy.

## Independent confirmation on previously unseen windows

**Passed both prespecified quality comparisons.** All 256 disjoint
windows (12,032 observed targets) were scored, not selected after
inspection; no window intersects the 2,129 excluded intervals. All
12 isolated GPU runs completed. Each candidate fold reproduced all
291 tensor identities from calibration and the cold/steady cache bill.
The external control's eight raw vocabulary-logit files reproduced all
256 native per-window NLLs with maximum absolute difference 0.0.

| 256-window confirmation, lower is better | PPL | Resident minus control | One-sided 95% upper | Two 128-history halves |
|---|---:|---:|---:|---:|
| HQLAN001 with 210 MiB terminal cache | **12.26491** | — | — | — |
| Native external Q4_K_M | 12.22869 | +0.296% | **+0.577%** | +0.203%, +0.390% |
| Static SQ3A0001 | 12.45037 | −1.490% | **−1.115%** | −1.447%, −1.532% |

This supports the +1% **relative perplexity** margin vs Q4 on this
sample and improvement over static three-bit. It does not establish
equivalence to BF16, faster inference, a general benchmark win or
independence from the underlying source corpus. The schedule was fixed
by layer parity; this is not learned per-token routing. Keep this panel
closed to tuning. Next: measure actual warm **and cold** serving costs
with equal 210 MiB of packed GPU cache for HARP, static three-bit and
static native Q4. Include the strong native-Q4 control before claiming
a quality–memory–latency advantage; repeat at a second budget before
publication or cross-family generalization.

## Replay

On WSL use the environment from the protected-lane study, including P
(absolute learned bank path), GGROOT (private WSL study root), the pinned
gguf-py and llama.cpp binaries, CUDA GPU 0 UUID and deterministic cuBLAS
workspace. With a fresh cwd run `scripts/score_resident_lane_tail.py run`
in a 4 GiB/no-swap scope, then `audit`. To replay the disjoint draw run
`scripts/freeze_recoverable_confirmation.py GGROOT PRIOR_LAYER_VALUE --out
confirm --after PRIOR_STRIDE --after-ladder PRIOR_LADDER` with actual paths.
Then run `scripts/confirm_resident_lane_tail.py ARM FOLD` separately for
ARM resident/q4/static, FOLD 0–3; run `audit` from that same study cwd
after all 12 jobs. Every new score is bound to the frozen input and tensor
identities. The independent audit checks the original full-vocabulary raw
Q4 logits on the WSL host; none are copied to Git.
Original WSL study: `lane-screen.LByGKP/tail-resident.X0vHb7/`.
[Receipt identities](evidence/mistral-resident-lane-tail.sha256).
