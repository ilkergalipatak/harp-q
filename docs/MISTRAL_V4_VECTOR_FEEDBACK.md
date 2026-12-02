# Does full-input error feedback improve both executable Mistral up prefixes?

Registered before conversion or scores, after the depth-transfer failure.
Use only WSL GPU 0, existing BF16 shards and the baseline's fixed disjoint
32×64 fit inputs. First 16 windows fit, last 16 held, two fixed eight-window
halves. No A/C/E or class labels during this preflight. Every layer, eight
fixed physical stripes 0/16/32/48/64/80/96/111, **all 128 rows** of each;
the exact weight count is 32 × 8 × 128 × 4,096 = 134,217,728.
Use actual original FP16 scales for both endpoints, fixed V4 table and one
existing 8-bit index per four weights per stage. No GPU inference changes.

Algorithm: compute dense uncentered input covariance H = XᵀX/n plus 0.1
times its mean diagonal on the diagonal. Process contiguous four-coordinate
words in original logical input order. In each conditional Schur metric
choose the nearest scaled codeword (lowest index on ties) and compensate
*all remaining coordinates* for that choice's error. Use the same algorithm
to encode the BF16-minus-actually-emitted-parent residual in the W4 stage.
Control: same conditional metrics, scales and residual construction, but
disable propagation in **both** stages. Original bank is a distinct control.
This is a vector-stage adaptation of second-order quantization, not a claim
to have invented it ([GPTQ, Frantar et al.](https://arxiv.org/abs/2210.17323)).
Compare to independent direct constrained minimization in small dimensions.
Check real encoded bytes with the CPU reader, parent binding, aligned
prices, and the feedback quadratic-loss decomposition for the full input.

Score the two prefixes against BF16 on the *same* actual baseline inputs:
W2 on unpaid groups, W4 on paid groups, weight output SSE by actual SiLU².
Weights in H are shared across rows; route weights are evaluation, not
teacher-forcing the candidate via a more favorable post-hoc metric. Report
W4 movement relative to the original paid endpoint separately. Compute
equal-layer mean candidate/stock SSE ratios after pooling within each layer.
Require W2 ≤0.95, paid W4 ≤1.02 on whole held set **and each half**, improvement
in ≥24/32 W2 layers overall, and lower held W2 ratio than no-feedback.
Only a pass justifies full-bank conversion and the previous matched A
language gate; a local SSE reduction is not a language or speed claim.

## Full-metric result: lower fit error did not transfer to unpaid W2

WSL2 physical RTX 4090 GPU 0, Mistral-7B-v0.1, 4 GiB host scope, no swap,
FP64 encoder/geometry, TF32 off. At identical frame prices, ratios to the
original (lower is better):

| Method | Fit W2 / W4 | Held W2 / W4 | Held W2 layers improved |
|---|---:|---:|---:|
| Full covariance, no error propagation | 0.9593 / 0.8572 | 0.9605 / 0.8614 | not a selection arm |
| Full covariance, error propagation | 0.1146 / 0.2056 | 1.0710 / 0.9299 | 3/32 |

Feedback W2 ratios in held halves were 1.0902 / 1.0505; W4 0.9795 /
0.8846. Paid output movement vs old W4 was 1.440 times the old paid SSE
to BF16 (ratio of squared norms, not net error increase). Each alternative
used 38,797,312 parent and 36,700,160 child framed bytes in the sample.
576 direct-Schur code checks, worst full quadratic-identity error 2.97e−13;
baseline predictions match the old fit receipt. **No full-bank or language
promotion.** Mac regenerated the exact JSON. Reproduce: WSL phase
`feedback-fit`; `scripts/audit_v4_feedback.py RECEIPT TABLE_PAGE`.
[Ledger](evidence/mistral-v4-vector-feedback.sha256); private evidence archive
`22350f9cc6fdd4ead5ac700f7aee3afad4074fca7b5cd63952205a0db1bd7aef`.

### Follow-up registered before the tile scores

Test whether the covariance **estimation dimension** explains the failure,
not whether tuning damping can rescue the first rows. Keep damping, FP16
scales, codebook, stage targets and order fixed. Encoder block diagonal
in the *existing* 128-input tile geometry, no cross-tile compensation.
Use eight nonoverlapping physical stripes 7/23/39/55/71/87/103/110 in all
32 layers. On these same rows rerun full-metric controls for the forward
fold. For tile-metric propagation and no-propagation, fit first 16 windows
and score last 16, then reverse. Original histories are reused, not a new
publication split. Require the previous W2/W4 gate separately in both
directions, and tile feedback to beat full feedback on forward held W2.
Report both controls even if neither passes. Only this fixed tile candidate
can progress from this experiment; no search over tile widths.

## Tile feedback result: better than full feedback, behind the control

Forward held W2/W4 ratios: full feedback 1.0668/1.4063; tile feedback
0.9649/1.0145; tile **no** feedback 0.9251/0.9095. Reverse held:
tile feedback 0.9556/0.9995, no feedback 0.9254/0.9008. Tile feedback
improved W2 in 23/32 and 25/32 layers but failed the registered promotion
rule in both directions. No language or serving test of propagated codes.
In contrast, no-propagation held W2 ratios in the four halves were
0.9295/0.9205/0.9304/0.9198. This is exploratory evidence for
[a separately registered disjoint-weight confirmation](MISTRAL_V4_SCHUR_ASSIGNMENT.md),
not a post-hoc reversal of this experiment's negative result.
Same WSL CPU/GPU configuration, all 1,728 CPU assignment checks passed,
worst quadratic identity error <1.47e−13. WSL phase `feedback-tile-fit`;
append `--tiles` to the original auditor. Byte-exact Mac replay.
[Ledger](evidence/mistral-v4-vector-feedback-tile.sha256); private archive
`1bdcfdf57ee4c060847578d6b49cb902e95100ad4f72177f53b21c2f0a0a010b`.
