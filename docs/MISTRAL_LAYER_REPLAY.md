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

### Six-scope result: exact online scoring with less repeated weight traffic

All six WSL2/ext4 RTX 4090 GPU 0 workers finished (driver 610.88, 2 / 4
GiB cgroup RAM, zero swap, batch one). The four original runs reproduced
**every FP32 score bit and every ordered page list** of the corresponding
online worker: 64 × 32,000 scores and 64 × 32 lists of 472 pages per
original row and cap. No change in argmax or loss relative to online.
Both sources matched across budgets, and reversing the last 48 IDs left
the first 16 scores and rankings unchanged at 4 GiB. These are two original
histories with repeated controls, not six independent texts.

| Host cap | Previously observed online file B per 64 IDs | Layer-major file B | Reduction | Online → layer-major H2D B |
| --- | ---: | ---: | ---: | ---: |
| 2 GiB | 172,714,098,688 | 8,872,001,536 | 94.86% | 188,366,716,928 → 8,758,231,040 |
| 4 GiB | 87,364,206,592 | 8,872,001,536 | 89.84% | 188,366,716,928 → 8,758,231,040 |

Each row paid 224 cold mandatory acquisitions plus 10,752 compressed GPU
hits, no RAM hits. All 2,048 position/layer optional queues were physically
checked. Measured host peaks 1,616,343,040–1,632,845,824 B; Torch peak
reservation 843,055,104 B; current mandatory layer arena 162,791,424 B.
These are different measurements, none is whole-device VRAM. File amounts
are requested guest payload, not physical NAND. No online speed claim.

Against the *dense64* HARP reference the Shakespeare row passed
(max abs 0.00007534, relative 0.00000295, no changed sets). WikiText
again **failed**: max abs 0.03036833, relative 0.00159228, 11 changed
sets / 88 replaced pages, no changed greedy ID; first difference at
position 8, layer 3. Per-row NLL was 2.17060127 / 3.57895541 on
WikiText / Shakespeare. The affordable scorer reproduces the online
behavior, including the known counterexample. The Mac auditor independently
regenerated the exact WSL JSON. All 1,146 WSL tests passed after the run.
Registration `4bba74a`, worker `db3c9e4`; [raw evidence pins](evidence/mistral-layer-replay.sha256).

### Replication: eight additional histories, eight exact online matches

All eight fixed 4 GiB histories passed: 512 scored positions,
**16,384,000 FP32 logits** and **16,384 ordered page lists** matched
their original online executions bit-for-bit; all eight loss differences
were exactly zero. Against the same-shape dense64 reference, all eight
passed the registered tolerance, with zero changed greedy IDs or page
sets, 15 within-set order changes and maximum absolute / relative
errors 0.00053144 / 0.00002598. None of these rows is the separate
WikiText row-zero counterexample. Comparing against both references
does not make them interchangeable.

For the eight admitted histories, file payload was **70,976,012,288 B**
(the original online workers requested 698,913,652,736 B); H2D was
**70,065,848,320 B** (originally 1,506,933,735,424 B). The eight host
peaks were 1,616,568,320–1,642,520,576 B, Torch reserved 843,055,104 B.
Hardware, caps, inputs, fixed arithmetic shapes, selection rule and
authentication remained as above. No throughput comparison was made.

The [previous external comparison](MISTRAL_PHYSICAL_SENTINELS.md) for
these exact windows therefore still applies: WikiText **−0.761%**
relative PPL vs Q4_K_M and Shakespeare **+2.506%** (positive is
worse; four windows/256 targets per source). The latter exceeds +1%
descriptively. This is not new external-engine execution, a full quality
cohort or evidence for unrestricted free generation.

An initial run (`layer-eight-v1`) inherited the Marian two-thread
setting; it wrote a score archive but the original worker rejected the
thread count and emitted **no accepted result**. Its scope/log are
retained and excluded, including its traffic. Fix `e4d482f` requires
OMP/MKL=8, OpenBLAS=1 and the registered cuBLAS setting before
launch; no model arithmetic, panel or threshold changed. All eight
scopes ran in fresh `layer-eight-v2`; 1,151 WSL tests then passed,
without skips. The independent Mac audit of the complete raw bundle
matched the WSL JSON byte for byte. [Checksums](evidence/mistral-layer-eight.sha256).

**Next decision:** before a costly two-source cohort, register the
physical sample, per-source uncertainty calculation and byte ceiling
against pinned Q4_K_M. At this measured payload, just 64 histories per
source under both budgets would request **2.27 TB** (256 would request
**9.08 TB**), before overhead. These are projections, not executed reads.
The [existing sampling diagnostic](MISTRAL_PHYSICAL_SENTINELS.md) shows
why 64 rows per source need not settle the quality margin. Keep the
separate external online latency and total-client-VRAM requirements.
