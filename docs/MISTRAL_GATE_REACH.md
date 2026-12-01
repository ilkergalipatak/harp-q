# Can the ordinary residual packets repair the calibrated W4 gates?

Weight-only diagnostic of the [sealed gate-only fit](MISTRAL_GATE_SCALE.md).
Its W4 scale fit improved W4 squared reconstruction error against BF16,
but worsened W6 and W8. The active document screen still uses W4 on every
gate. This diagnostic does not have any text, token IDs, losses or logits,
does not write an alternative pack and cannot influence that experiment.

Hold the two W4 bodies (including sign, magnitude anchor and group scale)
and the existing HQRA decoder fixed. For each BF16 gate scalar in all 32
matrices, compute four quantities separately at each depth:

- Actual squared error of the authenticated fitted packet sequence.
- Minimum attainable squared error if every remaining digit could be
  selected with the true weight in hand. W6 offsets are integers −2..1
  in units of scale/4; W8 offsets are all integers −10..5 in units of
  scale/16. The W8 oracle can change the W6 digit: it is an optimistic
  bound, not necessarily simultaneously optimal at both prefixes.
- Error remaining even with a *continuous* correction within that
  interval: the part attributable to the finite support, not rounding.
- Count and contribution of magnitudes above the upper endpoint with
  saturated nonzero W4 anchor seven. Record the pre-fit W6/W8 SSE too.

Stream each BF16 stripe once; verify both original publisher shard hashes,
the fit manifest, every fitted stage/parent/CRC and the previous weight
receipt. Reproduce the previous fitted W6/W8 SSE per layer within 1e−11
relative before interpreting the bounds. Sum all weights (do not average
layer percentages). If the oracle is worse than original SSE, merely
changing which existing tail bits are emitted **cannot** recover original
weight fidelity at that depth and frozen W4. Neither inequality predicts
perplexity, speed or improvement from a different codec.

## Result: the existing tail cannot undo W4 scale clipping

All 1,879,048,192 weights across 32 gate projections were checked on the
WSL CPU; no GPU or text was visible. Each layer reproduced the stored
actual SSE. Independent summation on Mac reproduced the totals.

| BF16 weight SSE, all gates | W6 | W8 |
|---|---:|---:|
| Original pack before scale calibration | 33.5962 | 9.8097 |
| Calibrated pack, actual stored digits | 46.8168 | 26.8213 |
| Best possible discrete digits at that calibrated W4 | 46.8168 | 26.3163 |
| Continuous correction within the same endpoints (lower bound) | 36.0901 | 25.5887 |

At W6 the existing digits already attain the optimum. At W8, allowing
even a different W6 parent can remove only **1.88%** of the fitted W8
SSE. The best attainable discrete SSE remains **1.394× / 2.683×** the
original, and is worse in each of the 32 layers at each depth. Range
alone accounts for 77.09% / 95.40% of measured W6/W8 SSE. At W8,
23,913,880 magnitudes above the maximum correction for anchor seven
(1.27% of all weights) account for 74.89% of the measured SSE just
through their distance beyond that endpoint.

Do not spend a GPU language run on merely picking different signed
digits at the same W4 anchor to recover the old W6/W8 weight error.
This is not a lower bound for another codebook, a different W4 anchor,
or target-token NLL. [Source and report pins](evidence/mistral-gate-reach.sha256)
are relative to the WSL `deployment32-v1` directory.

## Separate weight-only candidate, fixed before its pack is built

Test exactly two existing complete HQRA paths per 128-weight group: the
original and the W4 fit. Select the fit only if its W4 SSE is strictly
lower **and** its W2, W6 and W8 SSE are each no higher than original for
that same group. Otherwise keep original. Copy the complete scale and
four digit groups together; no serving-time choice, side table, extra bit
or new CUDA operator. Explicitly mark the new offline manifest; never
replace or mount it in the running WMT screen.

Read all encoded prefixes back, bind both input packs and BF16 shards,
verify all output stage sizes and confirm both old SSE sets. Only advance
this candidate to language development if it retains at least **25% of
the unrestricted fit's W4 SSE reduction** while not increasing any
prefix's SSE. This threshold is an engineering triage rule, not a test
of statistical significance. A pass does not establish language quality;
a failure does not open the 67-document reserve.

**Guard result: do not advance.** The separately written pack retained
421,634 / 14,680,064 fitted groups (2.87%). All 32 matrices were read back
through the ordinary packet reader; aligned stage lengths were identical.
Versus original, total weight SSE changed by −0.085%, −0.160%, −0.248%
and −0.350% at W2/W4/W6/W8 respectively. The W4 improvement was real but
tiny: (304.968410 − 304.481864) / (304.968410 − 252.774525) = **0.932%**
of the unrestricted W4 gain. This fails the registered 25% requirement.
No GPU language evaluation on this guarded pack; no change to the WMT
candidate or its reserve. Mac independently reaggregated the 32 layer
reports. The [separate conditional-table test](MISTRAL_GATE_TAIL_TABLE.md)
keeps the calibrated W4 exactly; it tests a different decoder for later
bits, not a third scale choice in the guarded experiment.
