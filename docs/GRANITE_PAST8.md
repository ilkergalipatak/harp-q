# Granite: does router-rank refinement work when preceding text is available?

Registered before creating the past-8 panels or reading conditioned scores.
No downloads, held-out data, changed quotas, or latency measurements. The
Q6 study motivates this explanatory development experiment, not promotion.

* Reconstruct the exact two existing 64×65-ID panels from the pinned
  WikiText **train** stream, publisher tokenizer and archived starts.
  Prepend exactly eight preceding source IDs to each row, with no inserted
  BOS, cheating lookahead, new samples, or changed target IDs.
* On GPU 0, run the original dynamic and opposite-panel-fit static HARP
  policies, plus native BF16 as a numerical control. Use deterministic BF16,
  batch one window, and the same 64-token scoring pass on all arms. Either
  give it no past (cold replication) or pass a GPU KV cache produced by
  the actual eight unscored IDs (warm). Reset every window. Verify cold
  predictions and target losses against the old recordings. Audit top-8
  routes and both projections' two upgrades across *all* positions, including
  the extra eight. This is a quality oracle, not a streaming-speed run.
* Primary diagnostic: paired dynamic/static PPL and one-sided 95% upper
  bound across the **same 4,096 targets per panel**, seed 620414, 5,000
  four-window block draws. Require upper <1 on both on warm histories to
  describe a reliable advantage there. Report both cold and warm first
  target NLL contributions; dynamic/native BF16 upper ratios separately.
  No changing the earlier failed native-reference decision or opening
  held-out data. A warm prefix costs eight extra forward positions.

Before collecting any Q6 warm scores: add the already sealed four-block
Q6_K as a supplemental external control on exactly the same 128 paired
windows. Prefill eight IDs without scoring, retain KV, then score the same
64 inputs/targets in one llama.cpp batch. Require the new scorer in its
original no-prefix mode to reproduce **every old binary target/pred/loss**
before accepting its warm counterpart. Apply the existing bidirectional
1% equivalence margin on both panels. This additional condition is not a
replacement for the failed primary cold Q6 comparison or the closed test set.

## Result: the aggregate refinement win did not survive genuine past context

RTX 4090 GPU 0, driver 610.88, WSL2/ext4. Batch 1, deterministic eager
BF16 PyTorch 2.7.1, frozen group32 numerical experts, or b6000 Q6_K with
four blocks on GPU and two CPU threads. Separate 6 GiB host/no-swap quality
workers. Input: 64 windows × 64 targets per panel, no BOS inserted. After
eight history IDs on GPU, every engine scored the original 64-token input
block; the prefill itself contributed **no** target loss. No latency warmup
or clock, tight memory guard, or fresh disk-traffic measurement in this test.

| Panel / true preceding IDs | Native BF16 PPL | Dynamic HARP PPL | Equal-byte static PPL | Standard Q6_K PPL | Dynamic/static PPL ratio (upper 95%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A / 0 | 20.7721 | 20.8341 | 22.1730 | 21.8280 | 0.93962 (0.94830) |
| A / 8 | 15.8713 | 15.9435 | 15.9458 | 15.9569 | 0.99985 (1.00499) |
| B / 0 | 21.9652 | 22.1495 | 23.3748 | 22.7402 | 0.94758 (0.95827) |
| B / 8 | 16.6474 | 16.6422 | 16.6158 | 16.5864 | 1.00159 (1.00385) |

Eight preceding IDs removed nearly all of the dynamic/static point gain
on A and reversed its sign on B. The strict upper <1 criterion failed on
both. On the first target, static minus dynamic mean NLL changed from
+3.746 to −0.007 nat on A and from +3.391 to +0.014 nat on B.
For warm dynamic vs native, the two upper ratios were 1.00928 and 1.00259;
this does **not** erase the original cold panel B failure (1.01139).
For warm Q6/HARP and HARP/Q6 the paired upper ratios were 1.009888 and
1.007925 on A, 1.003580 and **1.0100495** on B. A passes, B narrowly
fails, so no quality-matched speed test with this comparison. Keep the
unrounded decision; do not call it equivalence or infer inferiority merely
because equivalence failed.

All six no-prefix HF arms matched their original losses and predictions.
The mixed-policy cold route order and both projection-depth masks also
matched. Independent reconstruction checked 835,584 token/layer decisions
for dynamic/static, including all warm-up IDs, eight routed experts and
two upgrades in both projections. Both new Q6 no-prefix records matched
all original target, prediction and loss bytes. All 8,192 scored target IDs
were identical across cold and warm. Mac and WSL agreed on every decision;
three floating-point summaries differed by at most 3.56e-15, not the raw
scores. Linux 994 tests passed; Mac 967 passed and 27 explicitly skipped;
native CPU 13 passed and 20 platform-only tests skipped.

**Decision.** Keep the real on-demand packet loader. Do not claim that ranking
experts for extra precision helps throughout a sequence. Next, freeze a
distinct candidate: refine the top two experts to W8 only on the first
input after a KV reset, then use W6 for every selected expert while that KV
is live. A continued segment must **not** trigger a second upgrade at its
scoring boundary. Compare to always-refine and always-W6 on these same cold
and past-8 development windows. Do not promote on traffic alone: require the
one-sided upper PPL ratio vs always-refine ≤1.01 in all four cells, report
native BF16 separately, and verify selected-only file reads and logits on
the real native path before any speed study. At zero retention, authenticated
frame geometry predicts 291 MiB at a reset versus 270 MiB thereafter; this
is a prediction for the new policy, not a measured result. If quality fails,
report it; keep independent data closed rather than moving the threshold.

**Replay.** Archive `progressive-1/past8-v1`;
[input and worker pins](evidence/granite-past8.sha256).
`freeze_granite_past.py` reconstructs the histories from the original
train parquet. Each `granite_past_run.py` process gets only the authorized
assets, its extended panel and the opposite panel's frozen fit; no old
scores. The external worker uses `granite_past_q6.py` and the four-block
`granite_llama_control.cpp` linked against the original llama/ggml libs.
To replay without GPU, keep the prior study directories adjacent:

```sh
PYTHONPATH=src:scripts python scripts/audit_granite_past.py "$PAST" docs/evidence/granite-past8.sha256
```
