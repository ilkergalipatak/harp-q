# Two optional leaves per unchanged down scale group

Frozen before opening qpredict fit losses. Motivated by the [fixed-tape
intervention](MISTRAL_DOWN_FIXED_HEADROOM.md), not a retest of its fit.
Do not download data, mount the external reserve or use Q4_K_M for tuning.

Fit on natural control down inputs from qgroup train (32 × 64 positions).
Within each 128-column group, rank its 32 contiguous four-channel quads
by summed squared activations over the fit, breaking ties by original ID.
The first physical leaf holds the 16 hottest quads in ID order; the
second holds the other 16, also in ID order. No learned coefficients.
Only optional residual bytes change position; all scales, parents and
four two-bit digits within each byte stay untouched. Freeze one uint32
mask per group. Split is deterministic even if activities tie. Across
32 layers the map occupies 14,336 B (16,384 B padded to 4 KiB). Control
also receives an equally sized identity map. Separately disclose the
16 KiB overhead relative to unmodified serving; no per-token metadata
reload is assumed. No wire schema change for existing packs.

Require the fit worker to reproduce every archived qgroup center loss
and packet record. Then compare identity and trained maps on qpredict
**train fit only** (32 × 65 IDs). Verify disjoint ranges against qgroup,
qleaf, qswap and PROMPT_DEV seals before scoring. Both arms naturally
reselect the 112/224 down leaves from their current activations; up
59/448 unchanged. Do not freeze routing. Primary: suffix 17–64 paired
relative PPL, 10,000 resamples of whole windows, two-sided 95% interval,
seed 620482. Advance only if the entire interval is below zero, the
ordered-traversal/bill checks pass, and a real packed tail byte-level
round-trip agrees with the expected channel permutation. If it fails,
stop this layout, irrespective of energy capture. First 16 descriptive.
A pass is a training-panel screen; a native direct-read and GPU
qualification, independent quality and clocks would remain necessary.
