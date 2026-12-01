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

## Full model result (two existing development panels)

All ordered expert IDs and BF16 routing coefficients were identical across
the three arms at all 24 layers and 8,192 targets. The unchanged physical
packet values reproduced both archived development score arrays (target
losses and greedy predictions). Full-model PPL (lower is better):

| Panel | Full BF16 | Original dynamic | Last-block all W8 | Last-block BF16 |
|---|---:|---:|---:|---:|
| A | 20.7721 | 20.8341 | 20.8212 | 20.8156 |
| B | 21.9652 | 22.1495 | 22.1464 | 22.0773 |

One-sided 95% upper PPL change, in order A / B:

| Intervention | vs original dynamic | vs full BF16 |
|---|---:|---:|
| Last-block W8 | +0.092% / +0.131% | +0.660% / +1.095% |
| Last-block BF16 | +0.303% / −0.061% | +0.578% / +0.829% |

The BF16 intervention met the absolute 1% margin on both panels,
including previously failing B. B also improved significantly vs dynamic
under the registered test; A did not. Neither arm passed both conditions
on both panels. Large local MSE is not a proportional language loss.
No promotion of a last-block policy. For last-block W8 the theoretical
extra zero-cache bill is 2,752,512 file / 2,359,296 H2D bytes per token,
not a measurement. Development BF16 banks co-resided with decoded packet
banks in this diagnosis; do not use that footprint or timing as serving
evidence. RTX 4090 GPU 0, WSL2/ext4, driver 610.88, 6 GiB host scope /
no swap, PyTorch deterministic eager BF16, batch one, 64 scored tokens.

WSL `progressive-1/last-language.BmboXQ`, worker `9942683`, auditor
`427a203`. All raw losses, routes and coefficients replayed identically on
Mac: `scripts/audit_granite_last_language.py STUDY RECEIPTS_SHA`.
[Hashes](evidence/granite-last-language.sha256).
