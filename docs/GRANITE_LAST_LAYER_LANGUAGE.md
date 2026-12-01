# Does the largest local-error layer explain the language-quality gap?

Prospective diagnostic after the [cross-layer screen](GRANITE_LAYER_QUOTA.md).
Neither failed selector proceeds to a PPL study. Instead keep the original
dynamic routing, quota and weights in blocks 0–22. Intervene on block
23's **expert projections only** (both gate/up and down, all eight
routed experts): unchanged dynamic W6/W8, all W8, or original BF16.
Identical attention, residual, head, token inputs and router coefficients.
Final block chosen from development evidence; **not** a held-out discovery.

Use both existing full development panels, 64 original 65-ID windows and
4,096 targets each. Require all three arms' ordered routes to match the
sealed full dynamic run at every position/layer. Require new unchanged
arm's exact token predictions and per-target FP64 NLL. Compare each
intervention to dynamic and full BF16 using the existing 5,000 paired
bootstrap resamples of 16 adjacent four-window blocks, seed 620414.
Always publish PPL and one-sided 95% upper ratios. No new data.

To justify work on a final-block-specific deployable fix, require the
BF16 diagnostic arm to reduce NLL vs dynamic (upper PPL ratio <1) and
to meet the old <=1.01 upper margin vs full BF16 **on both panels**.
W8 is a separate positive candidate only if it independently satisfies
the same gates. Otherwise do not offer last-block restoration as an
answer to the language gap. BF16 restoration is not a deployed packet
scheme; all-W8 last block costs six additional W8 suffixes/token.
Neither is an equal-I/O comparison. No SSD/H2D or latency claim.
