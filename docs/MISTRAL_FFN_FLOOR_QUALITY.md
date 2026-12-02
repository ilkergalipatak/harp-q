# Can a resident W2 FFN base buy back language quality with a quarter of stage 2?

Development falsification, registered before scoring. Start from the
[Mistral placement screen](MISTRAL_RAM_PARENT_SPLIT.md). Use only the existing
64 × 65 development IDs (PROMPT_DEV), their already sealed external Q4_K_M
losses, and the original authenticated HQRA stripes in natural row order.
No new model, reserve text or previous learned down/up routing. All 32
attention blocks remain at W8. For each gate/up/down projection start at W2.
Refine individual **128-output-row stripes** to exact W4 using their second
stage, never skipping the parent. For this comparison the reference worker
may densely expand one layer on GPU; its time, peak and file reads are not
measurements of a 2/4 GiB serving engine.

Six fixed arms: stock W2; calibrated W2; stock W2 plus energy-ranked
quarter; calibrated W2 plus static quarter; calibrated W2 plus energy-ranked
quarter (primary); all FFNs W4 (coverage control, not a quality bound).
Each selector uses only that projection's current W2 output: sum squared
base scores within each stripe in FP64, top quarter, ties lower address.
Static selects every fourth stripe with a deterministic layer phase.
Exactly 28/28/8 frames per layer (gate/up/down); price full aligned frames,
not just useful digits. On the chosen rows replace the output by the true
W4 output, not W2 plus an uncorrected W4 digit. Calibrated W2 uses two
nonnegative magnitude centroids **per matrix**, fit to the same matrix's
W4 reconstruction without any texts, minimizing squared weight error
with the original per-group scale and sign/high bit fixed. Report those
96 × 2 FP32 values as additional metadata, outside per-token suffix bytes.
This is an explicit experimental decoder, not a silent change to HQRA.

Primary: on the last 48 targets per window compare calibrated energy-quarter
to Q4_K_M (one-sided 95% paired window-bootstrap upper relative PPL ≤+1%)
and to calibrated static-quarter (upper paired NLL difference <0).
Require ≤426,000,000 framed residual bytes per decode token; this is a
planning budget, not a latency guarantee. Report all arms and both source
halves separately. No changing thresholds or picking a new primary from
the table. Score complete causal windows; no incremental decode latency or
free-generation claim. Independently check a single-ID, real activation
from development row 0, position 32 for **each** of the 96 FFN projections
of the primary: only its selected optional frames may be read, use guest
O_DIRECT and validate parent/digest/CRC and the numerical result.
For that witness require the exact same stripe set, relative vector L2
≤1e−5 and scaled maximum absolute error ≤2e−4 for both W2 and refined
vectors. Count the entire W2 acquisition separately. This checks physical
matrix events, not a budget-capped full-model sequence. If scores fail
the external margin, do not infer serving speed from projected byte savings.

**Independent numerical follow-up, fixed after seeing the poor development
PPL, before native replay.** Re-run stock W2 and full FFN W4 on panel rows
0 and 32 in four fresh 4 GiB no-swap workers with the actual packed CUDA
kernel. Order row 0 W2/W4, row 32 W4/W2. Feed the original 16 IDs followed
by 48 individual IDs with an actual GPU KV cache, only allowed stage files
visible. Check all outputs against the corresponding causal batch reference:
report greedy differences and maximum/mean absolute suffix target-loss
difference; diagnostic numerical gate is zero different top-1 on the suffix,
mean ≤0.03 and maximum ≤0.15 nat per cell. The two windows do not replace
the 64-window development decision. Verify bypass of warm *baseline*
projection file reads for W2 at the wide cap; embeddings are additional.

**Follow-up on selector vs base, frozen after the original six results,
before the following candidates.** Keep the stock W2 code and unchanged
W4 refinements. Fit a weight-only table of W4-minus-W2 squared-error
mass for each 128-output × 128-input block, normalize by each matrix's
maximum and store as FP16. Predict stripe error using the current input
group's squared norm and this small table, not optional outputs. At the
same quarter coverage compare against the sealed stock energy selector
and Q4; promotion requires upper paired suffix NLL <0 vs stock energy,
≤+1% PPL upper vs Q4 and the same 426 MB limit. Two deliberately
non-deployable diagnostics rank actual W4-minus-W2 output error on their
own incoming activations, at 25% and 75% coverage. These minimize **local
projection** squared error at fixed stripe count, not global language
loss. They require all suffixes; neither their counterfactual selected
bytes nor reference clock can be reported as serving cost. Compare
same-input local error mass captured by all three routes at 25%.

## Result: resident and executable does not mean usable

WSL2 6.6.87.2, driver 610.88, RTX 4090 GPU 0 only, CUDA PyTorch
2.7.1+cu126, ext4, no swap/OOM. The six-arm causal reference traversed
224 projections per arm and used a peak 5,689,573,376 bytes of PyTorch
reserved GPU memory. The separate quality test is **not** the 4 GiB
serving configuration. Its worker had the first 64 IDs, not the 65th
targets or the sealed baseline. Per-position FP64 log normalizers and
target logits, plus the entire last-position vocabulary, allow offline
verification without storing hundreds of MB of logits per arm.
Each arm has the **same 3,072 suffix targets** in 64 development windows.

| FFN arm (attention W8 throughout) | Selected stage-2 MB/ID | Suffix PPL | Upper relative PPL vs Q4 (95%, windows) |
|---|---:|---:|---:|
| Conventional Q4_K_M | — | 11.973 | — |
| Stock W2 | 0 | 17133.712 | +179433.6% |
| Magnitude-fit W2 | 0 | 16577.113 | +167351.6% |
| Stock W2, energy quarter | 360.71 | 249.397 | +2631.3% |
| Magnitude-fit W2, static quarter | 360.71 | 10923.580 | +109762.3% |
| Magnitude-fit W2, energy quarter (primary) | 360.71 | 855.694 | +9408.5% |
| All FFN rows at W4 | 1442.84 | 12.932 | +9.92% |

MB are decimal framed *optional* stage bytes before any reuse, not
total reads of the batched quality worker. The primary beats static
at equal bytes (relative PPL −92.17%, upper −89.80%; 60/64 window
wins) but loses decisively to Q4: **+7046.62%**, including +7506.10%
and +6614.91% on the two 32-window halves. On mean NLL it recovers
41.42% of the gap between fitted W2 and full FFN W4. Offline fitting
read 2,973,761,536 framed bytes. Lower squared *weight* error from
the centroids did not buy language quality at quarter coverage:
the original energy selector with stock decoding was better. Even
the all-W4 comparator is +8.01% on average vs external Q4 (+5.83% /
+10.22% by half). This comparator does not mathematically bound the
perplexity of every mixed allocation or another quantizer.

**Physical check of the primary.** At one predeclared position, each
of 96 matrices independently reproduced its selected set from a real
input and its verified W2 prefix. The reader actually took 2,048
selected aligned second-stage frames (360,710,144 bytes); the guest
process charged 393,216 extra bytes, not counted as payload. Base
acquisition was another 1,530,920,960 bytes in this cold, matrix-local
witness. Largest relative L2 difference across the base/refined
vector checks: 1.22e−6; largest scaled max: 4.31e−6. These are **not**
96 successive tokens, an end-to-end adaptive serving clock, or a NAND
byte measurement. An initial isolated launch lacked a writable temp
directory; a first physical attempt correctly rejected an incorrect
body-only parent digest. The corrected reader checks the SHA of the
complete framed parent and still checks both payload digests, CRC,
identity and padding. Neither failed attempt contributed a score.

**Independent end-to-end control.** Four clean, one-GPU, 4 GiB/no-swap
workers used the compressed fused kernel, one actual 16-token prompt
then 48 single-token calls, GPU KV at all 32 layers, allowed prefix files
only, and a 1,728 MiB allocator limit. For both W2 and W4 on both rows:
zero different suffix top-1 vs the causal reference, maximum absolute
target-loss difference <0.000016 nat. Every warm W2 forward read **zero
projection bytes** from disk, not zero I/O (the embedding row still
reads 8,192 bytes/token). Full FFN W4 warmed reads were 1,102,053,376
projection bytes/token. Thus low W2 quality isn't an artifact of the
offline layer-major loop, and the prior wide W2 residency prediction
was physically realized. No serving latency claim from these controls.

### Can a better selector rescue this representation?

Not with the rules tested. The predictive table occupies **688,128 bytes**
for all 96 FFN matrices (not per ID). The reference computed all optional
outputs for diagnostics; only the earlier primary has physically witnessed
quarter reads. Stock energy-quarter PPL is 249.40 for comparison.

| Follow-up, stock W2 | Selected MB/ID | Suffix PPL | Relative vs Q4 | Upper vs Q4 |
|---|---:|---:|---:|---:|
| Weight-diagonal predictor, 25% | 360.71 | 393.89 | +3189.70% | +3825.96% |
| Local output-error oracle, 25% | 360.71* | 188.78 | +1476.68% | +1766.19% |
| Local output-error oracle, 75% | 1082.13* | 15.21 | +27.06% | +31.83% |

\*Selected volume only. The two oracles **inspect all W4 results** and
are not deployable selectors at these byte counts. On the predictor's
own states, the mean fraction of squared output error captured by the
top quarter was 27.74% from base-output energy, 27.87% from predicted
residual energy, and only 31.28% even with true local residual energy
(unweighted average of 96 per-matrix ratios). The predictor increased
PPL by 57.94% vs stock energy. A better local squared-error ranking
does not by itself imply better downstream language loss. At 75% the
oracle captured 79.52% of local error on its own states but spent three
times the selected volume. This is not a proof against all possible
language-aware selectors: it is strong evidence **against tuning these
128-row top-quarter rules on this base**. Keep the publication holdout
closed, do not ship the fit/predict variants as improvements.

**Next falsifiable change.** The W4-truncated W2 code fixes both sign and
coarse-bin membership *before* fitting the two magnitudes. The measured
scale-squared-weighted fraction in the high bin is just 12.1–14.7% across
the 96 fitted matrices (not a token statistic). Test a true W2-first
quantizer that learns both the assignment threshold and reproduction
levels per 128-weight group from the original weights, with dependency-
checked W4 corrections. A second FP16 magnitude per FFN weight group
would cost an additional 88,080,384 bytes over this base, before any
upper-stage metadata or padding. Reprice the actual pack and compare
**both** W2-only and complete W4 language quality against these sealed
controls at the same byte budget before testing another selector. This
is a planned candidate, not a result or a novelty claim.

### Reproduce

Use the same sealed WSL inputs; no downloads. Offline
`fit_ffn_floor.py PACK CRC OUT/fit.json` produces the pinned fit.
Extract the first 64 columns of the authenticated PROMPT_DEV as row-major
little-endian int64 in `OUT/inputs.i64`; the worker checks its SHA-256.
With a checkout under `OUT/src/`, use
`bash scripts/run_ffn_floor_wsl.sh PHASE R OUT [QUALITY_SHA]`. Phases
are `quality-run`, `physical-run` (takes quality receipt SHA), the four
`native-{base,full}-{0,32}` controls in the order above, and
`diagnostic-run`. Always use fresh output scopes.

Both raw archives are deliberately outside Git. [Evidence hashes](evidence/mistral-ffn-floor.sha256).
Mac verified 13 primary and 14 follow-up file hashes; both independently
recomputed reports have identical decisions/counts and maximum absolute
numeric differences 1.78e−15 and 3.71e−17, respectively. Replay without
Torch, CUDA or weights (`META` holds manifest.json and the sealed dev.npy):

```bash
export PYTHONPATH="$REPO/src:$REPO/scripts"
python "$REPO/scripts/audit_ffn_floor.py" "$OUT" "$META" "$OUT/q4.json"
python "$REPO/scripts/audit_ffn_floor_followup.py" "$OUT" "$META"
```
