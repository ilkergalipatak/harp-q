# Buy up and down FFN packets separately

Protocol fixed before the scores. Same Mistral-7B-v0.1 V4 bank, GPU 0
only, W6 attention, W4 gate, W2 bases, no added importance table. First use
calibration panel A to decompose the old 30-group result into neither
role, up only (30), down only (30/30/2), and both. Report actual causal
model losses and the interaction, not a sum of projected weight errors.

Compare fixed counts (W4 up; W4, W6, W8 down) of (30;30,30,2),
(60;24,8,0), (20;60,12,0), (46;46,0,0), (72;20,0,0) and (12;72,8,0).
All cost 92 physical leaves per layer. Test each with (i) the old single
energy rank and (ii) a two-pass router: rank up by squared SiLU gate alone
(sensitivity to an unknown up correction); purchase just those rows;
then rank down by squared *actual* intermediate activation after the paid
up corrections. Both ranks are per token over 112 physical groups of
128 channels, stable in group order. Down can be bought without an up
child, but down stages cannot skip their own predecessors. No predictor
fit, BF16 weights, new data or downloads.

Select one of the non-control equal-byte paths by lowest mean suffix NLL
on A (name breaks ties), only if both halves improve and pooled PPL is
at least 0.5% below the reproduced stock V4/30. Freeze a separate set C
of 64 WikiText-2 **train** windows, seed 620515, excluding panels A/B and
their previously recorded exclusions. Do not use B to tune this policy.
On C compare only the selected path with stock V4/30 and pinned Q4_K_M
on identical 3,072 targets. Internal gate: paired one-sided window
bootstrap 95% upper NLL <0, both halves lower, at least 0.5% lower PPL
than stock. External gate: upper relative PPL ≤+1% vs Q4. Keep both
decisions, even if just one passes. No publication split or family promotion.

Separately replay a calibration position across 32 layers from its own
quantized inputs using aligned direct reads from the unchanged bank;
log every offset/length. Up and down may be bought at different times,
so two syscalls on one group are legitimate but no repeated leaf or
unselected sibling can be charged. Compare with the dense oracle; this
is not a self-fed generation or a latency test.

## Result: the split is executable, but not a confirmed quality win

Windows/WSL2, RTX 4090 GPU 0 only; separate 4 GiB host scopes, no swap.
On calibration A (64 independent windows, 48 scored targets per window),
PPL was 24.767 without either role, 18.900 with up only, 12.780 with down
only, and 12.135 with both. Mean NLL effects from neither were −0.270318
and −0.661597, interaction +0.218474. The two isolated roles have different
prices: these are not marginal benefits per byte. The best eligible equal-byte
arm was (20;60,12,0) two-pass, PPL 12.028.

On untouched panel C: stock 13.1131, split 13.0696, matched llama.cpp
Q4_K_M 12.3863. Split won 37/64 windows, −0.332% vs stock; the paired
one-sided 95% upper bound was +0.680% (halves −0.591%, −0.072%).
Vs Q4 the mean gap was +5.516%, upper +7.376%. Neither gate passed.

The separate physical operator used the **confirmation** witness C (row 0,
position 16), on each layer's own quantized input. It admitted 2,560 of
2,560 requests, including 1,303 down-only groups; optional guest reads
422,051,840 B, cold parent/map/table/exception reads 1,077,022,720 B.
Wrong-file and absent-file tests isolated layer 0 up and layer 17 down:
2,480 admissions each, 422,051,840 and 408,862,720 optional B respectively.
Maximum relative L2 error across both projections was 1.48e−6.
This path issues 2,560 role-specific reads vs 960 in the previous joined
stock witness: equal bytes are not equal latency. No default change.
[32-channel follow-up](MISTRAL_SUBBAND32.md).
