# Can teacher probabilities fund a better unpaid up projection?

Matched follow-up to the [whole-model GGUF interventions](MISTRAL_GGUF_BACKEND_CONTROL.md).
No new weights, data downloads, deployment change or sealed evaluation text.
Three distinct WSL2 4 GiB host / zero-swap scopes, one physical RTX 4090
GPU 0. Untimed eager FP32, TF32 disabled, Torch 2.7.1+cu126, Mistral-7B-v0.1.
These are calibration results, not serving memory/latency evidence.

## Fit and freeze

Use the existing 32 calibration histories of 64 input IDs each. Mount only
the first 16 in fit, only the last 16 in hold. These sets have been used in
previous development studies; the hold set was not used to select this fit.
Do not mount A/C/E, the 65th ID, original BF16 weights or cached target logits.
The teacher is the qualified complete mixed Q4_K_M on the same math backend:
every raw quantized block agrees between the native and Python FP32 decoders;
the complete tensor ledger must match the pinned 291-tensor inventory.

For each layer, fit eight PCA directions B on the unmodified stock inputs
(1,024 fit positions). Pin signs, round B to FP16, then compute FP16
C = (Q4 up − stock W2 up) B in FP64. The local control uses B,C directly.
For distillation, choose gains for four consecutive eight-layer bands by
**full-graph teacher KL**, not weight error. Evaluate all 16 combinations
of {0.5,1.5}, plus the unit-gain local control. Pick lowest mean of the
16 per-history KLs (positions 16–63, T=1); prefer local on an exact tie.
Round scaled C back to FP16. Zero, local and frozen paths use the same
source bank and (20;60,12,0) optional quotas. Only unpaid up outputs use
the extra dot (x B) Cᵀ. Paid W4 rows still use the stock dot. Re-rank down
using the modified trajectory. The explicitly zero correction must reproduce
all stock logits at every position, bit for bit.

The physically ordered C block occupies 2,048 B per mandatory stripe. In
the first 64 stripes of each layer add 1,024 B of B, plus a 44-byte record
header in every stripe, binding layer, index and stock parent digest.
In hold, reconstruct *every* complete parent frame from its verified real
stock body and the frozen scaled record under a private study identity;
check SHA/CRC, decode and 4 KiB rounding. All 3,584 frames stayed at 37
pages. Max 3,116 B of 3,944 B padding consumed; 9,594,880 B total record
data incl. headers. Same aligned parent reads **does not** mean free
resident memory, uploads or compute. The stock worker does not read these
records. A new executable bank would have to rebind descendants, check
W4 fallback/prefix parity, price its catalog and time the actual worker.

## Primary result: do not open A

Frozen coefficients by band: **0.5, 0.5, 1.5, 0.5**. The unit of uncertainty
is one history (10,000 paired history bootstrap samples, one-sided 95%
upper for mean KL difference). Every full-vocabulary probe is reproduced
with an independent NumPy log normalizer; fit and hold source proofs agree.

|Mean KL to the conventional teacher, lower is better|Fit 16|Held 16|
|---|---:|---:|
|No correction|0.083107|0.077914|
|Equal-size local fit|0.077043|0.074915|
|Frozen logit-distilled gains|0.076890|0.074527|

The frozen arm reduced held KL **4.35%** vs zero; both eight-history halves
improved (ratio 0.9444 / 0.9708), upper difference −0.001631 nats. But vs
local, improvement was only **0.52%**, paired upper **+0.000678 nats**.
The prespecified joint criterion required ≥1% vs zero, both halves better,
and upper bounds below zero vs both zero and local. It failed on local.
This is neither a PPL improvement claim nor evidence for deployment.

## Secondary check: actual next tokens, same histories

After the primary gate failed, freeze everything and replay the same held
inputs in a third scope. Do not reopen fit or mount the unseen 65th ID.
Compare only positions 16–62 against their already-visible next IDs (752
predictions). Every KL array, vocabulary probe, source digest, factor
digest and computed frame price must match the previous run. The
offline auditor also checks the independent probe's chosen logit, top-1
and normalizer. This check is descriptive and cannot overturn the gate.

|752 visible targets (different from development panel A)|PPL ↓|Top-1 correct|
|---|---:|---:|
|Complete conventional teacher|14.02153|358|
|No correction|14.67495|352|
|Equal-size local fit|14.62129|353|
|Frozen logit-distilled gains|14.63160|351|

Frozen vs zero: −0.295% relative PPL, paired mean delta −0.00296 nats
(two-sided 95% history-bootstrap interval [−0.01205,+0.00766]); the two
half mean differences have opposite signs. Frozen vs local: +0.071%
relative PPL, 8/16 histories better. We have evidence that rank-eight
correction can reduce teacher KL within parent alignment, **not** a robust
next-token gain or an incremental distillation win. Keep stock.

**Next design to screen:** change the W2 representation itself, rather
than refitting four multipliers. Use a frozen, power-of-two input-channel
scale on *up* only (compensate the activation before GEMM and re-encode
both parent and child). First test exact unquantized equivalence and
actual mandatory bytes. On the existing fit/hold split compare against
ordinary and identity-scaled V4 on disjoint weight stripes; require
improvement on unpaid rows without degrading paid W4. No claim of novelty
for channel balancing. Do not time it or open a language panel just on
the strength of a local reconstruction metric.

## Reproduction

Use fresh output directories on WSL. The runner exposes only fit/hold/
suffix for this intervention. Use the fit receipt produced on that run:

```sh
bash scripts/run_gguf_control_wsl.sh "$r" "$d" "$d/distill-fit-v1" distill-fit
fit_sha=$(sha256sum "$d/distill-fit-v1/result.json" | cut -d' ' -f1)
bash scripts/run_gguf_control_wsl.sh "$r" "$d" "$d/distill-hold-v1" distill-hold "$fit_sha"
bash scripts/run_gguf_control_wsl.sh "$r" "$d" "$d/distill-suffix-v1" distill-suffix "$fit_sha"
PYTHONPATH=src:scripts python scripts/audit_unpaid_distill.py "$d/distill-fit-v1" "$d/distill-hold-v1" \
  "$fresh_report" --raw --suffix "$d/distill-suffix-v1" --ids "$d/schur-last.i64"
```

[SHA-256 ledger](evidence/mistral-unpaid-distill.sha256); private portable
archive `f0eba1b041c21d10edceec05b282f677736185338b678bc1a0534009d7cbe3bd`.
The 32 derived factor files stay on WSL and were rehashed there. Neither
they nor model weights are in Git. The independent Mac audit agrees
except for the final rounding bit of one relative-PPL percentage.
