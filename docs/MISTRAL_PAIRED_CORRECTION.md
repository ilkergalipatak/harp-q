# Mistral: upstream sensitivity and a paid, trained block correction

Registered before either worker was scored. Calibration research on
already available WSL GPU 0 assets; no E or publication split and no new
download. All indices zero-based. Two distinct questions:

1. Cross three binary switches (eight complete causal histories): original
   BF16-stored (FP32 compute) or V4-path weights for all seven projections
   of layer 0 (P), for the six upstream projections of layer 1 (U), and
   for layer 1 down alone (D). From layer 2 on, use the same V4 budget,
   rerouted on each history's own activations. If U is original and D
   is quantized, rank its real gated product with the same deterministic
   energy rule and buy 60 W4 / 12 W6 groups. Controls 000 and 001
   must reproduce the previous base and BF16-down logits exactly. Check
   hashes of full down inputs before every D pair. On panel A (64 × 48)
   measure four original-minus-quantized D effects in final NLL and their
   three differences from the 00-upstream effect. Joint centered paired
   95% bootstrap intervals over these seven contrasts, seed 620520,
   10,000 resamples of 64 whole windows. Primary interaction: effect at
   11 minus effect at 00. No deployment inference from privileged arms.
2. Fit **one** deployable FFN output correction per layer, rank eight,
   from the already separate 32-window fit set (1,536 suffix positions).
   On each layer's actual normalized FFN input X, use the difference
   between its original three-matrix FFN output on X and the funded
   student's FFN output on X. Neither labels nor a full-model teacher
   trajectory is needed. Fit along an uncorrected funded trajectory;
   do not refit on A. Take top eight right singular vectors V of the
   difference Y; ridge-predict YV using X, without bias or centering:
   B = Xᵀ(XXᵀ + λI)⁻¹YV, λ = mean diagonal of XXᵀ. Use FP64 for
   fitting, one deterministic sign convention, FP16 round each factor,
   FP32 apply y + (X B)Vᵀ. Same global rank and ridge for all layers.
   Each layer purchases 11 rather than 12 W6 groups, saving 143,360
   logical bytes, pays a 4KiB-bound authenticated correction record
   (two 4096×8 FP16 factors plus header/pad, 135,168 bytes). Keep all 20
   up/60 down W4 buys. Missing correction falls back to the funded V4
   output. Count the extra optional request. It is not a W2 prerequisite.
   No bytes, SSD, latency or residency claim without a physical replay.

Run baseline, funded/no correction and funded/corrected on A. Prespecified
internal gate vs the original baseline: at least 1% lower pooled PPL,
both halves lower, one-sided paired 95% upper NLL <0. Separately compare
to Q4_K_M (+1% upper margin). Compare unfunded loss from the dropped
leaf and the recovered quality; report all outcomes, including failures.
No post-hoc ridge/rank search on A. If favorable internally, require
physical integrity/fallback and replication on fresh, independently
sealed development text before any promotion; no serving or publication
inference from the layer-major language oracle.

### Follow-up registered after A language scoring, before held local geometry

The paid correction worsened A PPL, so do not open another text panel,
sweep its rank/ridge or deploy it. On this same A, evaluate the **frozen**
correction and no correction at exactly the same local FFN input on two
unchanged carriers: funded and corrected. Against the original three-matrix
FFN on each input, record per-window suffix sums of uncorrected SSE, corrected
SSE, correction norm squared and its signed inner product with teacher error.
Check the identity SSE1 = SSE0 + norm² − 2·dot. Reproduce the prior language
logits byte-for-byte. Report equal-layer mean SSE ratio, pooled ratio, layers
improving, both halves and paired two-sided window bootstrap (10,000, seed
620522). Contrast with the fit-panel ratios; no new weights or candidate.
