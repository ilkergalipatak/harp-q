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
ordered IDs, gate bits and applied precision. Training-time instrument
only, not an implementable router with access to a second model.

Use mean target NLL in nats, preserving paired windows. Report both
one-factor contrasts at each setting; symmetric weight effect is the
average of CM−MM and CC−MC, router effect the average of MC−MM and
CC−CM. These must add to CC−MM; interaction = CC−CM−MC+MM. Supply
descriptive two-sided 95% block-bootstrap intervals (16 adjacent
four-window blocks, 5,000 paired draws, seed 620414). This decomposes
this particular finite intervention on these development samples; it
cannot reopen the prior decoder promotion gate.
