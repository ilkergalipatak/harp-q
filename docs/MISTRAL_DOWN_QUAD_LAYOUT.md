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

## WSL2 GPU 0 result: stop this layout

Training reproduced the archived 2,048 control losses and all 64 route
records exactly. All 3,584 group masks differed from identity; 28,611
of 57,344 hot quads came from the previous second half. For layer 0,
all 4,096 rows / 14,680,064 bytes of the authenticated final W6 stage
passed the physical-order digit and inverse byte checks in memory.
This is not a GPU compact-reader test. The two scored arms each carried
the same 16 KiB table charge and 59 up / 112 down quota.

| qpredict fit, trained vs identity | Relative PPL (95% paired interval) | Better windows |
|---|---:|---:|
| First 16 targets | −0.381% [−0.886%, +0.093%] | 18/32 |
| Suffix 17–64, primary | −0.154% [−0.510%, +0.217%] | 17/32 |

Suffix PPL 15.51469 → 15.49076. The 32-window sample did not separate
the proposed layout from identity. Do not run clocks, claim an
equal-byte quality gain, or search variants on these windows. The
fixed-request BF16 diagnostic used a different panel: do **not** divide
these two estimates to report a “fraction of gain recovered.”

Three isolated full-model runs, same boot, RTX 4090 GPU 0; 224 ordered
projections and 5,880,938,496 logical framed stage bytes per 32-window
batch. These are teacher-forced numerical runs, not measured per-token
SSD traffic. A separate WSL auditor checked identities, the fit donor,
table cardinalities, budgets and paired intervals; the Mac reproduced
all final fields exactly from the compact receipts. Final CPU suites:
1,500 tests on WSL (26 explicit skips) and Mac (35 explicit skips);
Mac native CTest 35/35. WSL: `deployment32-v1/down-quad-layout-v1`.
Use the [hash list](evidence/mistral-down-quad-layout.sha256) with
`scripts/audit_down_quad_layout.py RUN OLD_QGROUP_CENTER TABLE_SHA FIT_SHA
IDENTITY_SHA TRAINED_SHA`.

Next question, not a result: can the lower-prefix fallback predict a
better value **when a packet is missing**, without changing the
selected upper weights, their byte budget or their reconstruction?
Test the available signal on disjoint weights before paying for
another model run. Keep the publication reserve sealed.
