# Can true next-token loss identify useful equal-price layers?

Register after the uniform Schur-assignment bank failed A. No new weights,
text, coverage or bitrate. The bank previously used activations on all 32 fit
histories, **not their successor labels**. This is a holdout for the layer
selector, not wholly unseen data for the encoder. Freeze the bank and use
only histories 0–15 for selecting layers. Score stock and 32 full causal
Mistral paths that each replace exactly one up projection's complete pair of
authenticated endpoints. Other layers, actual per-arm ranks and budgets are
unchanged. Each blind process sees 64 input IDs, not ID 65. Use 48 suffix
targets/window outside the scorer. This is a discrete language objective
with actual downstream rerouting, not a local activation error or a gradient.

Require both eight-window halves better and the upper paired bootstrap
NLL (10,000 common draws of whole windows, seed 620531, Bonferroni 32)
strictly negative for an eligible layer. At most four eligible layers,
rank by lowest paired mean loss, tie by layer index. If none pass, stop.
Otherwise freeze their mask before scoring their **combination** once
against stock on windows 16–31. That gate requires ≥1% lower PPL, both
halves better and upper paired 95% NLL <0 (seed 620532). Only a pass
opens the previously used A development gate; never promote from fit.
All choices address existing authenticated files. Bulk scoring is offline,
not a latency, physical I/O or production-memory comparison.

The first 16-row execution failed the preselection stock parity check:
8/1,024 stock losses differed by >0.001 nats from the historical 32-row
worker (max 0.012451, mean absolute 0.00003634). Top predictions and both
sampled rank permutations per layer agreed. No mask was accepted on this
run. Preselection correction: retain the historical physical batch shape by
repeating the **same** 16 authorized histories twice inside the worker;
do not mount the other half. Demand identical scores for both copies,
count only 16 independent window units, and retain the original stock
parity bound, selector, seed and thresholds. Keep the rejected receipt.

## Result: valid stock replication, no eligible layer

WSL2 RTX 4090 GPU 0. Matching the 32-row execution geometry without
introducing the other half restored stock NLL **exactly** (max difference
0). Every arm's two copies matched exactly. 17/32 individual replacements
had lower mean NLL on the 16 unique windows (768 suffix targets). Layer 3
had the lowest mean difference, −0.004063 nats, but its adjusted upper
bound was +0.003887; the smallest upper bound across all layers was
+0.000851. Zero eligible layers; frozen bit mask = 0. No held combination,
no A/C candidate rerun, no deployed change or latency credit. This is
insufficient evidence for this bank and this selector, **not** proof that
every individual layer is harmful.

WSL phases: `scripts/audit_schur_map.py prepare D`, `map-pair-fit ROOT D
CATALOG_SHA`, then `scripts/audit_schur_map.py fit D FIT_NPY --paired-batch`.
The earlier rejected 16-row stock results and diagnosis are retained.
Mac reproduced the frozen selector report byte-for-byte. [Ledger](evidence/mistral-v4-language-map.sha256);
private archive SHA-256 `117f59a235f55781f92707473c84bd8a6e60c60ab75c454c48583e8fc789f436`.
