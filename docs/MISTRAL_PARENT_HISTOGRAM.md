# Can the mandatory Q4_K parent predict its missing digits?

Weights-only protocol fixed before fitting. Keep the HQRPAIR1 streams and
the original 1,904-child stride unchanged. Each Q4_K subgroup has 32
weights sharing an affine scale. For weight i let h=q>>2. Its parent
knows the number of occurrences of h in this subgroup and the sum of the
32 high digits. Bin the count by upper-inclusive boundaries 1,2,4,6,9,13,20;
bin the sum into <44, 44..52, ≥53. These are the only predictors besides
layer, role and h. No child, text, activation or dynamic routing needed
to select a bin. The child always restores the original native nibble.

Learn the mean low digit for each of 32 layers × 2 roles × 4 high digits ×
8 counts × 3 sums; weight observations by squared native affine step.
Fit on even 128-row stripes only; score on odd stripes, reporting all and
the subset actually unpaid by the old mask. Empty bins back off to the
fit-only high-digit mean (1.5 for a missing high digit). Round both the
candidate and the matched fit-only high-digit-only control to FP16.
Also compare with the installed FP32 centers, not just the weaker of two
controls. The step-squared digit SSE is dequantized-weight SSE before
final FP32 rounding. Independently check direct FP32 weights on GPU 0.

Charge the actual 12,288 B FP16 table and a versioned SHA-bound descriptor
on top of the old 1,673,902,091 B bill **without** credit for retiring
the old centers. Require the result ≤1,673,914,919 B. Report logical
and page-rounded metadata separately. To earn a language calibration
run, require ≥5% less summed squared error on held unpaid stripes in
**each role vs both controls**, and strictly lower error in at least 24
of 32 layers per role vs both. No tuning the bins on holdout. A miss
means no language/latency run for this proposal. A pass still requires
actual selective execution and a disjoint language check. No model-family
or serving change on weight evidence alone.

Before inspecting errors, also require a *physical* budget proof. Store one
research-only metadata extent containing the original manifest, original
centers, stride bits, descriptor and losslessly DEFLATE-6 encoded FP16
table. Prefix with magic and five little-endian lengths, pad with zeroes
to 4096 B, keep the original aligned integrity index separate. Reopen,
decompress, hash and compare each item exactly. Credit packing the small
metadata members together, never unaligned packet reads or a smaller mask.
Both conservative logical bill and actual aligned logical extent bill
must fit the old cap to advance. This is not a new release format.

## Measured on WSL, RTX 4090 GPU 0

There were 1,792 held odd stripe pairs, 880 unpaid under the original mask.
On those unpaid weights the predictor reduced gate/up SSE by **2.461% /
2.379%** against installed centers and **2.447% / 2.364%** against the
matched fit-only control. Each role improved in 32/32 layers against both
controls. The consistent sign is real, but neither magnitude meets 5%.
No language or performance run for this candidate.

The 12,288 B table and 245 B descriptor cost 1,673,914,624 B on the
conservative bill (295 B slack). The reopened catalog occupied 12,288 B;
its table member was 8,590 B compressed. Rounded catalog + distinct index
+ selected payload cost 1,673,912,320 B. On GPU 0 the direct FP32
packet replay covered 1,879,048,192 scalar weights and checked a complete
paid stripe for each of the 64 layer/role combinations against native Q4_K.
Worst relative discrepancy of per-layer SSE with the CPU moment calculation
was 6.60e-9. This is reconstruction evidence, not FP16/BF16 model fidelity.

Reproduction: `scripts/screen_parent_digits.py scan GGUF BANK STRIDE NEW_OUT`,
then `fit NEW_OUT` rebuilds the numerical tables. In the existing private
study, `scripts/replay_parent_histogram.py BANK GGUF STRIDE` replays the
pinned screen on GPU in a 4 GiB/no-swap scope (use fresh output copies);
`scripts/screen_parent_digits.py audit STUDY BANK STRIDE` independently
refits and checks both weight studies against the receipts. [Evidence file
identities](evidence/mistral-parent-digit-studies.sha256).
