# Granite: full-model progressive MoE gate

Freeze before scoring. Keep all shared weights and KV in BF16, experts only
in four nested HQRA stages. W4 and W6 read two and three stages respectively
for both projections of exactly the current eight experts per layer. No
expert cache. Actual Linux O_DIRECT reads and compact-code H2D, then GPU
dequantization to BF16 and the original expert dot. No timing promotion.

Require byte-identical reconstructed BF16 weights at W2/W4/W6/W8 for real
input/output matrices of layer 0 expert 0 vs algebraic original-weight
oracle. Missing optional stage must fall back to a complete prefix. Then
compare W4/W6 streamed models against separately quantized resident dense
models on the two frozen BF16 prompts, including all vocabulary logits,
all 24 router sets and eight generated tokens. Count file and H2D bytes
independently of BF16 quality. Use a separate teacher-forced pass to compare
precisions to BF16 at the same token IDs, never after histories diverge.

Independent short-context language screen: select 128 fixed 65-ID windows
from the existing hashed WikiText-2 test file with the verified Granite
tokenizer. One uniformly sampled start in each of 128 equal positional
strata (seed 620413, interior margin 64 on both sides). Freeze before
scoring. No calibration on this test. Full-model causal teacher forcing,
64 targets per window, BF16 vs W4 vs W6. Report PPL and paired one-sided
95% upper PPL ratio, bootstrap 32 contiguous four-window blocks, 5,000
draws, seed 620414. For each precision require upper ratio <=1.01 vs BF16
for near-BF16 quality. An implementation pass cannot override a quality
failure. The large quality panel is a dense quantized control, not an SSD
throughput test. No model or runtime defaults change.

## Locked first result and separate development follow-up

All four one-expert depths and upper-stage fallback matched BF16-rounded
reference weights and dots. All top-eight sets and all 14 × 49,152 greedy
logits matched each depth's independent dense oracle. Eight generated
tokens per depth across two prompts. Actual O_DIRECT expert file/H2D MiB
per token: W4 168/148.5; W6 252/220.5 (BF16 expert file/H2D 576/576,
buffered control). This is weight traffic, not a latency result.

| Full-model 8,192-target screen | BF16 | W4 | W6 |
| --- | ---: | ---: | ---: |
| PPL | 20.5009 | 24.7656 | 21.5844 |
| PPL ratio to BF16 | 1 | 1.20803 | 1.05285 |
| One-sided upper ratio | 1 | 1.22455 | 1.06165 |
| Same top-1 as BF16 | 8,192 | 6,663 | 7,422 |
| Same top-eight expert set / 196,608 layer positions | 196,608 | 130,017 | 165,305 |

Both precisions failed the 1% near-BF16 threshold. W6 nevertheless beat
W4 in 121/128 windows. GPU 0 RTX 4090, driver 610.88, torch 2.7.1+cu126,
WSL2 ext4, batch 1, no weight cache or KV paging, host 6 GiB/no swap,
no network. Mac/WSL evidence in `progressive-1/` under the [BF16 archive](GRANITE_DEMAND.md).
Audit SHA-256 `a724be1da2cd06bcd76008b713b378cd512463d8e25f2c3033730140be107480`.

**Development protocol, fixed before its scores.** Do not choose a policy
on the above test set. Take 64 windows of 65 IDs by the same stratified
procedure, seed 620415, from the separately hashed **training** split.
On identical inputs score BF16, the existing W4/W6/W8, non-progressive
symmetric RTN6/8, and a nested interval W6/W8 diagnostic. All preserve
the BF16 shared path and same 128-weight group. The interval candidate
keeps the exact same W4 anchor, scale and storage cost, but subdivides
each original W4 magnitude cell into four equidistant subcells at each
next stage and reconstructs at the subcell midpoint. Clip edge cells
at zero and seven. This is a numerical candidate, not a reinterpretation
of existing HQRA bytes. Pair-bootstrap 16 four-window blocks, 5,000
draws (seed 620414); screen the least costly depth whose upper PPL ratio
vs BF16 <=1.01 and whose upper ratio vs same-depth legacy is <1.
Report all alternatives, even if none qualifies. Development selection
is not a held-out result; require fresh data, a distinct versioned packet
identity and real GPU loader parity before adopting a changed encoding.

No candidate cleared that gate. On 4,096 development targets BF16 PPL
20.7407; legacy W4/W6/W8 24.2330/21.6408/21.3086; interval W6/W8
21.7162/20.8916; independent RTN6/8 24.9492/20.9732. Interval W8
improved on legacy W8 (upper ratio 0.98926), but its upper ratio to BF16
was 1.01202. Report that as a failure, not a near-BF16 pass. Archive:
`dev/audit.json`, `fe76c88961dd7cac91bb7b24e27e095a88ccf87088b676c2af3ef2b04a18fdee`.

**Group-size diagnostic, locked before its panel.** Check scale error vs
model sensitivity by computing squared BF16-rounded reconstruction error
on both projections, layers 0–23, experts 0 and 31 (96 matrices, no text).
Then freeze a second, disjoint sample of 64 WikiText training windows
(seed 620416, exclude the previous windows plus 64 IDs on either side
and any shared exact 12-gram). Evaluate BF16, interval W6/W8 group128
and group32, standalone RTN6 group32. Do not search intermediate sizes.
Keep 128×128 tiles and four stages. Consider a depth for a new packet
format only if group32 upper PPL ratio <=1.01 vs BF16 and <1 vs group128
at that depth on this second development panel. Price additional FP16
scales, framing and H2D separately; nominal W6/W8 alone is not a byte
budget. No claim of byte equivalence across group sizes. This is not
independent test confirmation and does not change HQRA semantics.

Conditional test confirmation (before any new test IDs/scores): **only if**
the preceding group-size development gate selects an arm, freeze 256 new
65-ID test windows (seed 620417, one interior window per equal stratum)
excluding previous Granite test windows plus 64 IDs on each side and any
exact shared 12-gram with previous test or either development panel, also
between new windows. Score BF16, selected group32 interval, same-depth
group128 interval, group32 standalone RTN and same-depth group32 legacy
residual at identical IDs. All controls fixed, no early stopping. Bootstrap
64 consecutive four-window blocks with 5,000 draws, seed 620414. For a
quality promotion require upper ratio <=1.01 vs BF16. Separately report
whether upper ratio vs group128 and vs same-group legacy is <1; no superiority
claim vs RTN unless its upper bound is <1. A dense quality confirmation
alone never establishes physical traffic, speed, or implementation parity.

**Second development result: neither depth qualified.** Shortening the
scale group reduced relative weight RMS error on both projections (W8:
input 0.00740→0.00610, output 0.00750→0.00614), but did not buy a
demonstrable W8 language win over group128: upper PPL ratio 1.00247.

| Disjoint training screen | PPL | Upper PPL ratio vs BF16 |
| --- | ---: | ---: |
| BF16 | 21.9771 | 1 |
| Interval W6 group128 | 23.1530 | 1.06595 |
| Interval W6 group32 | 22.6919 | 1.03881 |
| Standalone RTN6 group32 | 22.4812 | 1.03014 |
| Interval W8 group128 | 22.1494 | 1.01154 |
| Interval W8 group32 | 22.1336 | 1.01078 |

For group32 W8 the point estimate was +0.712%, but upper +1.078%
missed the prespecified 1%. At group32, designed W6/W8 expert file
bytes/token would be 270/354 MiB, vs 252/336 for group128; H2D would
grow by 13.5 MiB/token. **These are design costs, not a new SSD run.**
Group32 was not promoted and no new held-out test panel was opened.
The predeclared conditional confirmation above was not triggered.
Development audit `0d6797e31e1fe1c2883b17202bc6c7256f0b5d5c64f6822a9245a490323a06e1`;
weight diagnostic `98b6819de911c5b06f7f7aecada1b6fdbd97a8c66f82f74f0313ad3151a59885`.
Independent Mac replay of the first test agreed on all integers, decisions
and logits; one floating PPL ratio differed from Linux by 2.22e−16.

Next Granite diagnostic, before more codebook proposals: evaluate matched
teacher-forced inputs with native BF16 router top-eight sets held fixed
vs the quantized path's own choices. Distinguish set substitution, gate
coefficients and expert-value error; oracle routing is **not deployable**
and should not be used as a production claim. The independently preregistered
Marian free-generation/streamed WMT gate is also still open.

### Frozen route intervention (development, not deployable)

Reuse only the first 64-window **training** panel (seed 620415); keep the
original HQRA W6 experts, BF16 shared path, batch 1, 64 teacher-forced
targets per window. Record BF16's full 32 router logits for every layer
and position. On the W6 expert path cross two choices independently:
the ordered top-eight list from that path or BF16, and the mixture
coefficients from current or BF16 logits restricted to the chosen eight
and normalized there. Thus even a changed expert has a defined coefficient.
Do not use router output to change target tokens. Require the untouched
BF16 and W6 controls to reproduce the previous development predictions;
the reconstructed self/self router must reproduce the native router's
actual grouping, gates and expert sizes. Record all four PPLs, paired
block-bootstrap upper ratios vs ordinary W6 and BF16, and residual NLL
with both routing interventions. A negative difference means improvement;
no presumption that either intervention helps. A residual gap includes
expert-value error propagated through later layers; it is not a pure
per-layer weight-error estimate. No new test data, no packet/threshold
change, no deployable policy or latency claim from oracle interventions.

**Control failure and separate deterministic protocol, before any intervention
scores.** The strict historical BF16 replay above failed; that attempt is
ineligible. Even identical unhooked native calls changed predictions. On the
first eight training windows, enabling deterministic algorithms only for the
192 CUDA `index_add` mixture reductions reproduced the all-deterministic losses
exactly, twice. Neither router metadata nor the observer hook explained the
drift. Treat old multi-token quality figures as realized runs, not bitwise
baselines; close-to-threshold screens require deterministic confirmation.
The single-token physical parity claim has a different denominator.

New diagnostic: keep panel, model, W6 codec, factors, bootstrap and all
arms unchanged. Set deterministic algorithms **on for all**. At BF16 and
W6 first run the ordinary model with no hooks; demand exact per-target loss
and argmax plus all ordered top-eight IDs in a separate observer/reconstructed
pass, on 4,096 targets. A failure stops the study, not a tolerance increase.
Report differences to both historical controls separately. The four-cell
oracle is a new within-run controlled diagnostic, not a successful replay of
the older control, an independent test result or an amendment to its gate.

**Deterministic result.** Complete 4,096-target two-pass controls matched
all losses, argmaxes and 98,304 ordered top-eight decisions per precision.
Historical BF16/W6 argmaxes differed on 141/135 targets, respectively.
Training-panel PPL: BF16 **20.7721**, natural W6 **21.6310**, BF16 lists
only **21.6819**, BF16 coefficients only **21.6315**, both **21.6463**.
The forced lists corrected all 15,734 differing sets, but the combined
arm retained a +4.21% PPL gap to BF16 (upper +5.76%). Its ratio to natural
W6 was 1.00071 (upper 1.00481); none of the three upper bounds vs natural
W6 was below 1. The result does not support oracle routing as a sufficient
fix. Do not infer that every individual route change is harmless.
The new deterministic archive is `progressive-1/route-deterministic-v2`,
receipt `c15dcc3a8f7f4d3b305063c76ff3b5039c4f26d41803b25221da84db40c46561`.
The original failure and two isolated diagnostics remain under `route-dev-v1`.

**Next projection intervention (frozen before mixed scores).** On the
same locked training panel, with deterministic reductions and natural
routing, cross BF16 and existing group128 HQRA W6 for the expert input
(gate/up) and output (down) matrices. Quantize all 32 experts in all 24
layers of the indicated matrix type only. Require ordinary BF16 and
all-W6 token predictions and losses to reproduce the just-sealed live
controls exactly. Report all four PPLs, paired bootstrap upper ratios to
both controls, and designed incremental bytes per type and per recovered
NLL (the type sizes differ). If either restoration clears the 1% upper
bound vs BF16 on training, it remains a **development-only intervention**,
not a signal to tune on held-out data or claim SSD performance.

**Projection result, 4,096 training targets.** Both native controls
reproduced the sealed deterministic losses, argmaxes and top-eight sets.
Lower PPL is better. MiB are **designed selected-expert costs/token**,
not new measurements of mixed physical streams.

| Expert input / output | PPL | Upper PPL ratio vs BF16 | File / H2D MiB |
| --- | ---: | ---: | ---: |
| BF16 / BF16 | 20.7721 | 1 | 576 / 576 |
| W6 / W6 | 21.6310 | 1.05703 | 252 / 220.5 |
| BF16 / W6 | 21.5737 | 1.04974 | 474 / 457.5 |
| W6 / BF16 | 21.6201 | 1.05900 | 354 / 339 |

Restoring only input bought 0.002653 mean NLL for 222 additional file MiB;
restoring only output bought 0.000505 for 102 MiB. Neither gave a reliable
improvement vs W6 (upper PPL ratios 1.01025 / 1.00658), nor passed the
1% BF16 margin. Restoring both bought 0.040516; the non-additive term
accounts for 92.2% of that observed improvement. This is a **whole-model
interaction**, not a causal percentage for any single expert. No precision
default changed. WSL `progressive-1/projection-dev-v1/audit.json`
SHA-256 `8adfa06754029a5e815d55fbb0777c48b48baf1e4b0709d1af5b8c29c5019a2a`.
Mac replay matched PPLs and all gates; maximum upper-ratio difference
2.22e−16. Next test **whole selected experts** (input and output together),
not another router-only or single-projection replacement. Keep an equal-byte
control and deterministic reductions; screen on training before any new
test window, packet release or physical speed claim.

Follow-up: [equal-byte whole-expert selection](GRANITE_SELECTED_RESIDUAL.md)
beat calibrated static on training but missed the BF16 margin; the
[matched physical clock](GRANITE_SELECTED_CLOCK.md) reduced observed latency
without clearing both 10% mean thresholds. A **different**, [RTN8-exact
progressive reference](GRANITE_RTN_ANCHOR.md) cleared the development margin
at its full endpoint; no deployed format, lower-prefix or speed claim yet.
