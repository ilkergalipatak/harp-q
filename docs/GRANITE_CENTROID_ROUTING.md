# Granite W6 calibration: which targets changed, and why?

Development diagnosis only, following the [closed two-table comparison](GRANITE_W6_CENTROIDS.md).
Keep the same 64×64 targets/panel, publication decoder unchanged. No
threshold retuning, new weights/data, or speed claim.

**Descriptive partition.** Align the target NLL with the input position
that predicted it. First classify each of its 24 layers by changes in the
ordered eight experts, unordered active eight, and unordered W8 pair.
Assign the target to exactly one class across its layers: identical IDs
and order; order-only (same packet identities); changed W8 pair only;
changed active set only; or both types of set change somewhere. In every
class report count, improved/tied/worsened targets, gross NLL gain and
loss, net signed NLL, and changed top-one predictions. Reconcile every
target and the whole-panel PPL ratio. Use all 16 original adjacent
four-window blocks for heterogeneity; show the range of means dropping
one block at a time, not a new pass criterion. A changed ID need not cause
a physical miss. Equal IDs don't mean equal gate coefficients, and earlier
positions can affect later ones via attention.

**Crossed causal control.** Separately, on WSL GPU 0, record the natural
router logits from each decoder at every layer/position for these same
inputs. Replay midpoint (M) and centroid (C) expert reconstruction with
each of those two *entire* router tapes: ordered expert identities, W8
assignment and actual BF16 mixture coefficients. Compare MM, MC, CM, CC
(weight decoder first, routing donor second). Self-replays MM and CC
must reproduce their natural per-target losses and predictions exactly,
not just approximate PPL; every crossed dispatch must match its donor's
ordered IDs, gate bits and applied precision. Development-only instrument
only, not an implementable router with access to a second model.

Use mean target NLL in nats, preserving paired windows. Report both
one-factor contrasts at each setting; symmetric weight effect is the
average of CM−MM and CC−MC, router effect the average of MC−MM and
CC−CM. These must add to CC−MM; interaction = CC−CM−MC+MM. Supply
descriptive two-sided 95% block-bootstrap intervals (16 adjacent
four-window blocks, 5,000 paired draws, seed 620414). This decomposes
this particular finite intervention on these development samples; it
cannot reopen the prior decoder promotion gate.

## GPU 0 results

Same full Granite and settings as the [parent experiment](GRANITE_W6_CENTROIDS.md):
two already-used development panels of 4,096 targets, all 24 layers.
Both self tapes recovered every archived target loss and prediction
bit-for-bit. All crossed arms used the donor's ordered IDs and BF16 gate
words with both projections refining the first two experts.

| Panel | MM / MC / CM / CC PPL | Weight effect (95% interval) | Routing effect (95% interval) | Total (95% interval) |
|---|---|---|---|---|
| A | 20.8341 / 20.7513 / 20.7786 / 20.7131 | −0.00226 [−0.00355, −0.00111] | −0.00357 [−0.00642, −0.00087] | −0.00583 [−0.00889, −0.00279] |
| B | 22.1495 / 22.1018 / 22.1478 / 22.0925 | −0.00025 [−0.00194, +0.00165] | −0.00233 [−0.00629, +0.00165] | −0.00257 [−0.00706, +0.00201] |

Effects are nats/target; negative is better. Interactions: +0.00082
[−0.00411, +0.00501] and −0.00034 [−0.00460, +0.00380]. On B most of
the *point* change follows the tape, but even its sign is uncertain.
This intervention moves expert choice, precision assignment and mixture
coefficients together: it does not identify which of those three matters.

The descriptive groups below are disjoint. Each entry is target count /
summed calibrated-minus-original NLL; sums are not per-target means.

| Panel | Same order | Order only | W8 set only | Active set only | Both sets |
|---|---:|---:|---:|---:|---:|
| A | 57 / +1.182 | 832 / −5.826 | 527 / −2.140 | 1,374 / −7.686 | 1,306 / −9.398 |
| B | 51 / −1.753 | 848 / −2.697 | 545 / −3.407 | 1,337 / +1.943 | 1,315 / −4.626 |

A improved in 13/16 adjacent four-window blocks; B in 9/16. On B the
active-set-only group contained 647 improved and 690 worsened targets.
Neither this grouping nor the crossed tapes is an SSD traffic or latency
measurement. Keep the serving decoder unchanged; no held-out expansion.
WSL subtree `w6-centroid.ydg3zN/route-cross.sLxosB`; worker `3eab6cc`,
auditor `e63b5f5`. Run `scripts/audit_granite_route_cross.py STUDY LEDGER_SHA`
and `scripts/localize_granite_centroid.py PARENT_LANGUAGE_STUDY`.
The Mac reproduced every contrast and localization; only B CC's displayed
PPL differed by one FP64 ULP. [Hashes](evidence/granite-route-cross.sha256).
