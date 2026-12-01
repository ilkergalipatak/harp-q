# Physical teacher scoring in the original online arithmetic shapes

The [one-block scorer](MISTRAL_BLOCK64.md) preserved same-shape dense
quality but not the online WikiText result. For a known history try
interchanging the **layer** and **decode-time** loops, not changing the
attention or projection shapes. Run one real 16-position prefill and
48 single-position updates per original layer. Keep its seven mandatory
compressed prefixes only while that layer is active. Demand-load each
on its first invocation; keep neither decoded matrices nor optional page
unions. Compute every position's selected pages from its actual activation,
with original parent checks, exact direct queue and unchanged CUDA arithmetic.
Keep activations and KV on GPU. An unknown future token cannot be supplied
to this scoring-only schedule.

Freeze before testing: same four original row-zero sources/budgets and
two 4 GiB reversed-suffix controls, in the [block64 order](MISTRAL_BLOCK64.md).
Both originals already have sealed actual online outputs, including the
WikiText failure against dense; **reproducing**, not removing, that
difference is the test. Require all 64 × 32,000 score bits and all 64 × 32
ranked page lists to match the original 16+48 online worker exactly at each
cap. Also check unchanged first-16 bits when only the later inputs change,
and bit equality across caps. No rescoring, clamping, threshold relaxation
or new shard. Report tolerance metrics if exactness fails, not as a pass.

The original cold acquisitions require at most 162,791,424 compressed
payload bytes in any one trained layer. Replace the larger cross-layer
cache, don't add to it. Require 224 mandatory disk acquisitions and
10,752 mandatory GPU hits, no RAM hits, exactly 8,872,001,536 guest file
payload bytes and 8,758,231,040 H2D bytes per 64-position history under
the original 2/4 GiB host caps, no swap, same Torch allocator ceiling.
Reconcile actual per-position, per-layer queue receipts and 64 embedding
reads; parent-visible scope evidence and actual GPU peaks required.
Six rows (53.232 GB of requested payload), no full cohort or speed claim.
This trial runs **after** the separate Marian clock and regression, not
beside it. It does not change online serving or qualify total WSL client VRAM.

### Reproduce without exposing the comparison to the worker

Use the [teacher64 launcher](MISTRAL_TEACHER64.md#reproduction) with
`--layer-replay` and a fresh study. The per-layer decoder call relies on
the pinned [Transformers 4.51.3 Mistral implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/mistral/modeling_mistral.py):
capture the real prefill/decode arguments from layer zero, then apply them
to the original decoder layers while their own KV grows. The supervisor
supplies only 64 IDs. The 65th ID, archived score tensors and ranked
page plans are visible only to the **offline** auditor. After extracting
the study alongside the original `teacher64-v1` records:

```sh
PYTHONPATH=src:scripts python scripts/audit_mistral_block64.py \
  STUDY RECEIPTS_SHA WIKI_CONFIRMATION --layer-replay
```

`online_exact` is the registered decision, not `dense_quality_pass`.
Preserving the original online WikiText discrepancy would be a successful
mechanism reproduction and a **continued failure against dense64** on
that row. Neither result measures free decoding latency.

### Next decision, specified before the six results

Only if exact on both original histories and both controls, try the same
scorer on **all eight** [already streamed sentinel histories](MISTRAL_PHYSICAL_SENTINELS.md)
at the original 4 GiB cap. Check all logits and ordered pages against
each archived online execution, not just row loss; no fresh dense oracle
or external-engine run is necessary. These are additional histories for
this scorer, not fresh, unseen test data. This would request 70,976,012,288
file bytes in total, excluding admission/metadata. If the first test
fails, locate the first differing layer/position before sending new
histories. Neither outcome alone authorizes a full-panel run.

The eight-scope launcher uses the original teacher64 invocation with
`--layer-replay --sentinel-rows --qualified-layer-replay PRIMARY_JSON PRIMARY_SHA`.
It rejects an incomplete qualification before any GPU scope starts.
Use a new study: the archived dense/online clocks must remain untouched.
For independent replay pass `--layer-replay --sentinel-qualification
PRIMARY_SHA` to the same auditor (the primary JSON must be present at
`WIKI_CONFIRMATION/layer-replay-v1/result.json`). Two different SHAs are
involved here: the **new eight-worker ledger** and the **previous six-worker
result**. This replication measures fidelity and logical bytes, not speed.
