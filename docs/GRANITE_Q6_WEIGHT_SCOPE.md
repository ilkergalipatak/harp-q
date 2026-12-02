# Is the Granite Q6 language contrast an expert-weight or shared-weight effect?

Prior standard Q6_K quantizes shared weights too, whereas HARP-Q keeps
publisher shared weights. Do not replace that standard baseline. On the
same llama.cpp b6000 scorer, cross the two **existing** GGUF payload banks:
B = original shared and experts, E = original shared and Q6 experts,
S = Q6 shared and original experts, Q = standard Q6. Expert set is exactly
three 3-D expert arrays in each of 24 layers. Check all 242 tensor names,
logical shapes, types and payload identities after writing each hybrid;
do not requantize. Keep tokenizer, RoPE, router architecture and all
model settings unchanged. Record the two file sizes; unequal bytes prohibit
an equal-memory or latency interpretation.

Untimed 4/25 offload on GPU 0, 6 GiB no swap, context/IDs/settings of
the old development A/B runs. Score both hybrids on all 64×64 targets
of each panel. Use the sealed B,Q score files as anchors and repeat their
14 full-vocabulary fixed forwards with the same executable before the
interventions. No new panel, held-out reserve or speed test.
Report mean NLL in all four arms, first target and 63-position suffix
separately; allocate half the interaction to each factor using the average
of its two conditional effects and also report the interaction. Call a
factor dominant on a partition only with same-sign contributions accounting
for ≥75% of the signed contrast on both panels. Assess HARP vs E on the
whole 64-position panels using existing paired four-window/5,000-draw
two-direction upper PPL ratios ≤1.01 on both. This tests scope matching,
not equality to BF16, reproduction of autoregressive routes or improvement
of HARP's deployed policy.

Follow-up registered after scoring the cold windows, before scoring E
with history: keep the same E file, original eight-token development
histories and both panels. Require a new past-capable executable run at
width zero to reproduce E's previous raw score records exactly. At width
eight score the same final 64 targets, not the eight conditioning tokens.
Reuse the sealed past-8 HARP dynamic records, with the same two-way 1%
criterion on **each** panel. No timing, tuning or new data. If the
comparison changes with history, report the cold and warm results together.

After that follow-up, complete the same-engine past-8 factorial to
distinguish a context-dependent expert penalty from an apparent shared
weight effect. Score only the two missing arms B and S; require both
width-zero byte controls again and reuse the sealed Q past-8 scores.
For each panel estimate paired differences in each symmetric contribution
(past-8 minus past-0, nats per scored target) using 5,000 resamples of
four adjacent windows, seed 620414. Call an expert-penalty reduction
replicated only when its one-sided 95% upper difference is below zero on
both panels. Report shared effects including signs; no new speed or
equivalence test. This is a development diagnostic, not a new holdout.

## Measured results

Windows / WSL2 Linux 6.6.87.2, ext4, RTX 4090 GPU 0, driver 610.88.
One sequence at a time, context 128, 64-token scoring batch, two CPU
threads, four GPU blocks, llama.cpp b6000. Quality only. B, E, S and Q
use the same engine and metadata; H is the already sealed PyTorch HARP
dynamic policy. A and B are reused development panels, not independent
evaluation sets for model selection.

| Parameter origin | Panel A PPL, no past | Panel B PPL, no past |
|---|---:|---:|
| B: original shared and experts | 20.7889 | 22.0043 |
| E: Q6 experts only | 21.6764 | 22.7208 |
| S: Q6 shared weights only | 20.9337 | 22.0632 |
| Q: standard Q6 | 21.8280 | 22.7402 |
| H: HARP dynamic | 20.8341 | 22.1495 |

B and Q each reproduced all 14 × 49,152 fixed FP32 scores bit for bit.
The E file contains 990,904,320 expert and 255,004,672 shared payload
bytes (1,247,644,544 including the header/padding); for S these counts
are 2,415,919,104 and 106,565,632 (2,524,220,288 total). These hybrid
files are controls, not new HARP formats. Comparing numerical PPLs does
not demonstrate equal resource use.

For the whole cold windows, experts account for **85.7% / 94.6%** of
standard Q6's excess NLL over B. The average expert contribution at the
first target is +2.6580 / +1.9393 nats; shared contributes −0.00594 /
+0.00544 nats. Across the other 63 targets the expert effects are only
+0.000294 / +0.000844, and shared effects +0.007162 / +0.001706.
Only the complete window meets the predeclared same-sign dominance
rule on both panels; neither the first target nor the suffix does.

| HARP vs E on the same targets | HARP PPL | E PPL | HARP/E change | Upper 95% HARP/E | Upper 95% E/HARP |
|---|---:|---:|---:|---:|---:|
| A, 0 prior tokens | 20.8341 | 21.6764 | −3.886% | 0.966901 | 1.046787 |
| B, 0 prior tokens | 22.1495 | 22.7208 | −2.515% | 0.983635 | 1.035307 |
| A, 8 prior tokens | 15.9435 | 15.8281 | +0.729% | 1.014165 | 0.999347 |
| B, 8 prior tokens | 16.6422 | 16.5487 | +0.565% | 1.010063 | 0.998904 |

The past-capable scorer reproduced both E no-history streams exactly.
**The sign reversed on both panels.** The new upper bounds exceed
1.01 even on B before rounding. Neither cold nor warm establishes
two-way ±1% equivalence on both panels. Do not open the independent
reserve or promote a quality-matched timing clock for this pair.
The standard-Q6 comparison remains [separate](GRANITE_PAST8.md).

### Why the same-engine Q6 contrast changes with history

Both new B/S controls reproduced their old no-history score files
byte for byte. Using all four arms with the **identical** past-8 histories:

| Panel | Expert effect, 0 → 8 prior IDs (nats/target) | Upper 95% on paired change | Shared effect, 0 → 8 prior IDs |
|---|---:|---:|---:|
| A | +0.04182 → −0.00229 | −0.03627 | +0.00696 → +0.00646 |
| B | +0.03113 → −0.00180 | −0.02460 | +0.00176 → +0.00202 |

The reduced expert penalty replicated on both development panels. The
shared contribution did not show a corresponding replicated decrease
(upper changes +0.00438 / +0.00624). This identifies a context-sensitive
*external Q6* effect on fixed targets; it neither proves a change in
expert routing is the cause nor that quantization improves sustained
language quality. It also does not attribute all cross-engine HARP/E
differences to expert weights. Do not treat cold 64-token windows as
representative of a continuously populated KV cache.

### Offline reproduction

Use the original sealed `progressive-1` at `$PR` and the new
`granite-weight-scope-v1` at `$D`. Only compact hash ledgers belong in
Git. The scorer did not mount old score files; they are needed by the
replay, not the model worker. See the [seals](evidence/granite-weight-scope.sha256).

```sh
export PYTHONPATH=src:scripts
python scripts/audit_granite_weight_scope.py "$D" "$PR" "$E_SEAL" "$S_SEAL" "$B_RUN" "$Q_RUN" "$E_RUN" "$S_RUN"
python scripts/granite_scope_past8.py audit "$D/past8-v1/scores" "$PR" "$E_PAST_RUN"
F="$D/history-factor-v1"
python scripts/granite_scope_past8.py factorial "$F/B" "$F/S" "$D/past8-v1/scores" "$PR/past8-v1" "$B_PAST_RUN" "$S_PAST_RUN"
```

WSL and Mac agreed on every decision and raw record. One reported cold
ratio differed by 1.11e−16 in floating-point replay. The completed
history-factor report was byte-identical.
