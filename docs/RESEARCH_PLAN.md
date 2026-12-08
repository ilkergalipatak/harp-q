# HARP-Q research plan

Last updated: 2026-12-03

[Linux acceptance ledger](LINUX_ACCEPTANCE.md): compare only matched
denominators; distinguish packet padding from launch-inclusive disk reads.

**Current cross-architecture decision.** Keep the SSD → RAM → GPU,
on-demand packet mechanism. Do not infer a universal quality or latency win.

[Live progressive projection](MISTRAL_LIVE_PROJECTION.md): on one actual
Mistral matrix the native v2 stream matches its same-prefix independent
reference. But even a perfect call-level selector on one known input misses
the Q4_K distortion anchor at both tested byte budgets. [Whole-packet
optimization on four disjoint histories](MISTRAL_PACKET_QUALITY.md) did
not close that gap. The [exact-endpoint cold/warm replay](MISTRAL_PACKET_ANCHOR.md)
did restore the target projection at 30 MiB per call after one cold
partial call and 848 KiB of genuine reuse. The [GPU graph](MISTRAL_ANCHOR_GRAPH.md)
now demonstrates that recovery on all 32 fixed-history decode calls:
logit RMS fell 83%, yet the complete KV tolerance still failed. In
[free generation](MISTRAL_ANCHOR_GENERATION.md), warm reproduced 4/4
nine-ID continuations vs 3/4 permanently partial. No external quality
or timing claim. [Changing only child coding](MISTRAL_ANCHOR_COLD_PRICE.md)
still costs 488 KiB above the cold 30 MiB cap. Separate exact cold
storage feasibility from approximate cold-to-warm inference; do not
open cross-architecture confirmation on these short generation results.
The [subsequent parent+child codec](MISTRAL_ANCHOR_PARENT_PRICE.md)
removed the cold approximation on this layer at 30 MiB, with exact
score/KV hashes vs full framed control. The GPU run did not pass its
resource condition for timing. [Cross-layer price](MISTRAL_ANCHOR_LAYER_PRICE.md)
with the coder frozen passed on **3/3** preselected other Q4_K matrices.
[Simultaneous graph substitution](MISTRAL_ANCHOR_JOINT.md) was exact,
but doing all reads per token is materially worse than respecting cache
residency. [Equal placement](MISTRAL_ANCHOR_MATCHED.md) retained that
exactness and saved 5.12% of target bytes, only 0.0874% of whole-model
weight bytes. Prioritize compulsory gate/up traffic and fair static
transport controls before expanding the study to other architectures.

The [448-group gate/up census](MISTRAL_GATE_TRANSPORT.md) now answers
that comparison: exact coding cut the nine-forward whole-model bill
4.38% internally but only 0.031% against the same-quality compressed
static twin. The [cache/precision bound](MISTRAL_GATE_FRONTIER.md)
misses 5% even with every low-window terminal omitted and a proven best
native stage placement. Close this byte-only path; do not chase rounding
or infer a speedup. The next dense-model question is whether skipping a
previously mandatory middle can be supported by a paid-prefix decision
at acceptable external quality. Count the whole-model cost, expose the
same precision options to static baselines, and keep any development
quality screen separate from an independent publication panel.

[Physical middle-packet demand](MISTRAL_MIDDLE_DEMAND.md) verified that
exactly 224 of 448 optional ranges were read on demand in one real
width-one GPU projection replay. A seven-per-layer paid-energy selector
won a restricted local comparison, but [equal-budget placement across
layers](MISTRAL_MIDDLE_RATE_CONTROL.md) gave **17.7× less local error**
with a fixed table. [Full 32-layer language evaluation](MISTRAL_MIDDLE_LANGUAGE.md)
then improved the old 19.58173 PPL to 19.34754 / 19.30601 on 576 targets;
external Q4_K_M was 19.28420. Neither candidate passes the prespecified
upper +1% external margin. The better 217-group table is also executable
with the HARP source: at the same precision and gate/up bank disk cap its
whole-model byte bill is 5.37% smaller than the enumerated flat whole-record
alternatives; with room for duplicate versions the read gap is only 0.083%.
The [physical same-weight comparison](MISTRAL_MIDDLE_RESULTS.md) now
confirms that whole-record result on actual GPU 0 inference. Keep three
denominators distinct: successful model-file reads, guest process I/O,
and host SSD traffic (not measured). A reader that can skip part of a
fixed group is a stronger control than flat whole records. Do not use
the 5.37% number against that control: it actually read 21,049,212,928 B
vs HARP's 21,023,739,904 B, only **0.121%** apart, with exactly matched
scores and KV. The high/low crossover reproduced all 576 scheduled
losses; even the high hybrid throughout missed Q4_K_M's +1% upper
margin (+1.963%). No directional error carry-over was established.
Close this fixed-table mechanism test. Next distinguish genuinely unknown
budget changes from a two-endpoint table that can be compiled in advance;
give the baseline identical information and measure the selector's cost.
Revisit the high endpoint on independent inputs. No new speed claim,
publication panel, architecture confirmation or model download on these data.

The [online cache-lease study](MISTRAL_ONLINE_LEASE_RESULTS.md) now
closes that **two-endpoint byte** hypothesis for the tested architecture.
Three unannounced grants (0/105/210 MiB), one physical pair and all
59,049 ten-call orders: actual file saving 0.251%, best possible order
0.953% vs the whole-group-retaining seekable control. When a simple
two-endpoint format may retain the same native refinements, it serves
arbitrary low/high masks with the same payload and 224 fewer reads per
pass. Do not market unpredictability or the scripted transition as the
research contribution. Native entropy decoding, not file I/O, dominated
sampled group delivery here; the optional C++ lookup cut complete group
delivery time 21.6–22.9% for identical outputs. This optimization is
equally available to a strong comparator. Evaluate dynamic *choice*
against a fitted equal-price table, not against another reader that
is denied the same information or ability to cache the upgrade.

On [eight timing-new Mistral histories](MISTRAL_FRESH_VERIFIER.md), two
C++ verifier threads cut HARP's median nine-forward sum by 22.97% at
unchanged weights, storage traffic and memory limits. Native llama.cpp
Q4_K_M nevertheless won 8/8 comparisons. Its PPL was also descriptively
lower; the paired quality interval is too wide to establish equivalence.
Retain this as a replicated **internal systems** result. Do not open a
new Marian/Granite confirmation panel on its strength. For Mistral,
the [exact-byte physical placement test](MISTRAL_RAM_EXCHANGE.md) has
now rejected exchanging 22 common tensors for 99 coupled groups: fewer
calls at identical bytes but 0/8 faster requests. Keep that RAM
placement. A [one-group direct-read lookahead](MISTRAL_GROUP_LOOKAHEAD.md)
then reduced HARP's median nine-forward sum by 18.98% vs the incumbent
and 21.04% vs a matched serial worker (8/8 wins against each); p95 also
fell, at unchanged guest reads and exact full scores/KV. The physical
witness shows coupled reads actually overlapping existing packet checks.
This is scheduling at fixed precision on development histories, not
better language quality or a justification for opening held-out data.
The fresh external replication still favored llama.cpp Q4_K_M **8/8**
(11.816 vs 13.533 s median; HARP p95 +24.78%). Keep the lookahead as
the new HARP comparison arm, not as evidence of external superiority.

The [current-group middle proof](MISTRAL_MIDDLE_PROOF.md) preserved
exact states and won 8/8 against each control, but only reduced median
request time 1.91% vs the read-ahead incumbent and 4.62% vs matched
serial, below the registered 5% gate. Keep the incumbent. A separate
physical trace identified nine actual same-layer down-projection misses
(370.125 MiB/decode), with 144/144 exact H2D ownership windows.
[Borrowing the existing common-file scratch](MISTRAL_DOWN_LOAN.md)
then produced a measured internal win. On GPU 0, staging these nine known
misses earlier in the same layer reduced the median nine-forward sum
13.418 → 12.171 s (−9.30%, 8/8; p95 −11.32%) at identical guest reads
and unchanged sampled board peak. It passed the matched serial control
as well. This event-fenced candidate, not the rejected middle-proof
worker, was measured in the independent native comparison. Marian/Granite
confirmation remains conditional on the dense result. The fresh external
panel **failed**: HARP 12.240 s vs native 11.792 s, 0/8 requests, p95
+9.72%. On the matched decode positions HARP was faster 24/24 when
terminal residuals were already on GPU and slower 40/40 when it read
them. This split is not causal. Profile the ordinary terminal reads,
first-use fill, release and hits separately before changing placement
or prefetch. Keep the original quality reserve closed.

The [qualified terminal-path profile](MISTRAL_TERMINAL_CHAIN.md)
separates that association: on ordinary misses, terminal direct read
and verification averaged 109.56 and 67.28 ms; H2D averaged 14.05 ms
(8.51 excluding observer-sensitive first decodes). Moving 210 MiB of
existing host capacity to terminals would add 630 MiB/request in
guest reads and failed the proxy screen. Keep placement. Screened
alternative: one verified terminal in flight while preparing the next
independent group's parents within the same layer. The fixed traces
justify a physical witness only, not a latency or quality claim.

The [one-ticket GPU witness](MISTRAL_ROLLING_TICKET.md) now confirms
actual next-group overlap on all 2,496 eligible transitions in the
early arm (zero in serial). Score/KV identity, read extents and H2D
bytes were preserved. Two rejected prefill admissions are archived
separately. Verification overlap is not user-visible speed: compare
only the three fresh, uninstrumented arms under matched allocator and
memory settings, not their profile traces. That comparison passed:
14.753 → 13.617 s versus B (−7.70%, 8/8, p95 −10.44%) and −7.09%
versus matched serial. E won all 40 terminal-reading positions against
both HARP controls. Fresh native replication **failed**: HARP 13.510
vs Q4_K_M 11.777 s, 0/8, p95 +36.54%. A synthetic host-copy loop
was ~9× slower at the fixed allocator thresholds. Do not promote this
configuration over the historical incumbent or open a cross-family
panel. Isolate allocator cost on the unchanged graph, then require
strict real default-allocator eligibility before a speed claim there.
The reversed-order full-graph check now demonstrates the sensitivity:
two histories run twice, unchanged B at 12.113 s default vs 14.697 s
fixed (+21.33%, +2.53–2.62 s on all four paired observations). Keep
the original default-allocator down-loan baseline. Next price parent
staging and certify a default-allocator rolling path; do not subtract
this penalty from E or infer an unmeasured native win.

The [default-allocator parent-copy profile](MISTRAL_DEFAULT_PARENT.md)
now rejects a new staging buffer: even the entire measured copy
interval was <3% per request in both full-model traces. The original
rolling ticket, unchanged, passed both warm-started physical
witnesses under the default allocator without extra measured IO.
Fresh E timing passed both HARP controls (−7.65% / −8.67%, 8/8
against each). Against fresh native Q4 at the same enforced limits,
E won all eight histories, 11.270 vs 11.819 s, and decode p95 fell
2.65%. **External gate not met**: 4.64% median time reduction is
below the required >5%; no new independent quality test. The
conditional 32-layer cold-prefill opportunity screen passed on
both traces (5.94% / 5.76% optimistic coverage). Measure ownership
and first-use cache fill on the current graph before intervening.
Do not infer saved time from coverage, use the quality reserve, or
advance the classic Transformer/MoE external timing panels yet.
The [current-graph cold-prefill witness](MISTRAL_PREFILL_OWNERSHIP.md)
now resolves the 32-layer ownership question. A fence-only observation
failed; a fresh independently checked expanded-output witness passed
64/64 physical chains at unchanged guest/H2D bills. Its own two
opportunity bounds were 5.86% / 5.80%; **not measured savings**. Proceed
to the registered within-layer serial/early intervention. Do not remove
SHA checks or substitute another set of histories for the actual clocks.
The [actual cold loan](MISTRAL_COLD_LOAN.md) then reduced median cold
prefill 21.85% at unchanged bytes and scores. The registered **whole
request** comparison failed despite 8/8 wins and 5.25% lower median:
decode p95 was 3.475 ms higher than incumbent. No native or cross-family
promotion. A single independent 16-history, two-period replication is
frozen without scores; separately test the prefill and whole-request
hypotheses. Do not retry the original panel or relax its p95 threshold.
The [renewed-scratch qualification and resource screen](MISTRAL_RENEWED_CLOCK.md)
subsequently qualified all 16 histories, but the first fresh timing
control failed host memory admission. An adaptive RAM policy preserved
the full numerical graph while selecting zero/full retention in separate
development scopes; this reveals a concrete I/O trade-off, not a new
latency or external quality result. Physical observations changed no
decisions (0/58). The matched-start resource pilot then refused the
first process before any optional retention. Attribute the pre-retention
footprint, not decode clocks or new model panels, next.
The [first-admission study](MISTRAL_FIRST_CHARGE.md) then observed that
file-backed charge dominated the between-process difference. A minimal
native consumer reproduced an entire real Q4_K tensor without loading
the model framework. The next native gate is a real GPU activation
multiply, not a claim that a single weight expansion runs Mistral.

The [eight-prompt Mistral admission](MISTRAL_MC1_STATIC_CONTROL.md#completed-eight-prompt-qualification)
separates generated output agreement from faithful online packet selection.
At both host budgets all requests emitted the four reference token IDs;
fixed passed 8/8 ordered-reference gates and dynamic 3/8. Time only the
three qualified prompt pairs per budget. Keep the other five in the
fidelity denominator and in untimed traffic analyses.

The [matched-width physical Q4 pilot](MISTRAL_MC1_PHYSICAL_PROMPT_Q4.md)
used all eight natural traces. The short Shakespeare panel was materially
worse than Q4 despite tight streamed-vs-own-reference scores. Its
[32-row/source actual-stream replication](MISTRAL_MC1_DEPLOYMENT32.md)
gave lower mean PPL than Q4 on both sources but failed the registered
joint +1% margin (upper bounds −1.365%/+1.562% WikiText/Shakespeare).
Retain both results. Use same-text positional controls to distinguish
sampling and execution shape; do not tune on the single boundary swap
or infer external latency at equal memory.

The [matched-history decode qualification](MISTRAL_MC1_DECODE_HISTORY.md)
now retains GPU KV for 48 post-prefill single-token forwards in both
engines. Two sentinel requests passed all physical checks. The frozen
32-row/source expansion measures **decode-only** quality; do not reuse
the lower prefill average or a different execution shape as its control.

At 64 positions the [expanded Granite verification](GRANITE_FULL64_AHEAD.md)
found that correct generated IDs can conceal wrong full logits and expert
routes. The original four workers failed and were never timed. The first
divergence was isolated to a single gate coefficient. The corrected worker
matched the frozen oracle on 18 distinct requests at both caps and both
fetch modes. Eight counterbalanced GPU-0 clocks then found **24.94% /
21.51% lower mean** and **26.60% / 24.59% lower p95** ongoing step time
at unchanged guest file and H2D bytes. In contrast, choosing retained
expert slots once from the prompt [failed all four traffic gates](GRANITE_PROMPT_SLOTS.md);
do not promote that placement policy. On the
classic Transformer, the [first-step Marian band](MARIAN_SENTENCE_BAND.md)
screen failed on development traces (460 vs 427 disagreements); no WMT run
or quality claim for that rule. Neither result changes the dense Mistral
throughput/latency tradeoff or its external quality gate.

The [second Mistral autonomous pair](MISTRAL_FREE16_REPLICATION.md) reproduced
all 16 emitted IDs per source and all selected page sets at both RAM caps.
One internal Shakespeare ranking changed, at the same position/layer in
both workers, with no different file extent. The registered strict gate
therefore blocks replication clocks on this pair. With the same captured
activation both rankers reproduced every energy and rank on GPU 0: the
discrepancy is upstream of the selector. The independent [whole-window
quality bound and causal development screen](MISTRAL_WINDOW_POLICY_FLOOR.md)
address the harder external question without treating this permutation
as a language-quality loss. Its subsequent prefix-only selector failed
the registered two-source external test. Do not sweep more confirmation
chunks. The [same-byte up residual](MISTRAL_RESIDUAL_CELLS.md) halved W6
weight MSE and improved natural dynamic development PPL by 0.278%, but
worsened fixed-page PPL by 0.128%; do not open its external test. Crossed
GPU forwards attribute the dynamic improvement to the representation on
either token-dependent page schedule. The [always-used down-only candidate](MISTRAL_DOWN_CELLS.md)
subsequently passed fixed and dynamic development at unchanged packet sizes,
and both 512-window external panels against original and Q4_K_M. The external
upper relative PPL limits vs Q4 were +0.030% and −0.353% (margin +1%).
Its direct-file/pinned-RAM/fused-GPU down projection now matches the CPU
oracle on two trained layers at every prefix and on both host caps.
The **whole model** then reproduced four greedy tokens per source and
exact cross-cap outputs. One intra-set rank exchange on WikiText failed
the strict gate. The isolated permutation reproduces within the dense
oracle's own final-history recomputation; the two sources' physical
decisions matched their first-issued dense ranks. A separate prospective
replication is needed; no external clock or weaker primary criterion.
The previously excluded Shakespeare
cohort is now conditionally feasible, not physically validated.
For MoE, the new [per-request coverage ledger](GRANITE_REQUEST_COVERAGE.md)
separates the token's sparse selection from a 64-position request's
broad expert working set; the latter does not imply simultaneous residency.

At [post-first-token arrival](GRANITE_STAGGERED.md) Granite saved real
file/H2D bytes in both budgets, but wide throughput lost in one order
and mean/p95 ongoing ITL rose. For a single request, [certified-reader
profiling](GRANITE_CERT_PHASES.md) puts direct pread at 28.40% / 26.99%
of continuation time. The [physical single-request trial](GRANITE_READ_AHEAD.md)
staged just the next **already selected** expert on a host thread. Its
first eight prompts passed at both caps with identical numerical output
and physical expert traffic (mean −25.78% / −21.84%). Eight disjoint
prompts replicated this (−24.96% / −21.10%). All 16 prompt means improved
at both caps. The [dedicated counterbalanced crossover](GRANITE_BALANCED_CAPS.md)
confirmed the small-ahead vs large-serial result on all four adjacent
pairs, with lower actual peaks. That specific cross-budget comparison
was not timed at 64 positions. The [initial long attention screen](GRANITE_CONTEXT64_ADMISSION.md)
failed before the later repairs and same-budget clocks above. This is an internal
latency comparison, not improved perplexity or external speed parity.
[Cross-family transfer](READ_AHEAD_TRANSFER.md) depends on when the next
required data becomes known: on Marian's existing measured miss windows
the current W4 base offers only ~2% matched overlap, below the 5% screen.

Latest WSL2 wave, one RTX 4090 only: the [Granite decode clock](GRANITE_CERT_CLOCK.md)
passed both budgets (~46% lower mean at unchanged precision, scores and
traffic vs the previous **internal** reader). The [Marian phase diagnostic](MARIAN_PHASES.md)
identified obtaining packed codes, about 35% of measured fc2 and 15% of
the whole fenced decoder call. The [file-miss split](MARIAN_FETCH_SPLIT.md)
attributes ~56% of fetch but only ~6% of total decoder time to preadv;
frame validation is ~2.3% of total. Neither is a stand-alone route to
eliminating the folded-static latency disadvantage. The [selected-band
CUDA kernel](MARIAN_UNPACK.md) reduced mean free-sentence / matched decoder
time by **12.41% / 11.08%** against eager dynamic at identical outputs
and file/H2D bytes, but still cost **1.72× / 1.70×** folded static.
Retain it for dynamic-policy research; do not claim a static speed win. The
[physical Mistral block scorer](MISTRAL_BLOCK64.md) passed dense fidelity
and suffix controls on both rows but failed online equivalence on WikiText.
Keeping the online arithmetic shapes while [replaying within each
current layer](MISTRAL_LAYER_REPLAY.md) did match all online scores and
ranked selections on those same rows at 2 / 4 GiB. It retained the known
WikiText discrepancy against dense64 while requesting 8.872 GB per row;
this is known-history scoring only, not a faster free decoder.
The gated eight-history 4 GiB replication also passed all 16,384,000
online score values and 16,384 ordered page lists bit-for-bit. It
does not expand the archived Q4_K_M quality panel or fix the initial
WikiText dense discrepancy. The [registered external cohort](MISTRAL_PHYSICAL_COHORT.md)
stopped after its 16-scope pilot: the full draw cannot meet the Shakespeare
Q4 margin and the required fidelity simultaneously. On the physical
quartets, PPL vs Q4 changed +4.741% / −0.381% (WikiText / Shakespeare);
vs archived equal-page static it changed −0.391% / −1.511%.
Do not redraw. Next compare the actual quality and I/O of a physical
fixed-band control with reuse, without claiming external parity.
Evaluate it separately as a known-history scorer; retain the token-by-token
worker for generation and the externally matched latency test. The [offset
screen](MISTRAL_PHYSICAL_SENTINELS.md#design-diagnostic-before-allocating-a-larger-physical-run)
does not justify launching 33 TB of small-panel replication by default.

The [layerwise Mistral prompt](MISTRAL_LAYER_PREFILL.md) now executes the
quality-selected model with one mandatory read per projection and separate
optional selections per input position. Measure first-token and subsequent
latency separately; preserve the two-source quality decision. For native
reproduction use the [candidate-specific payload](MISTRAL_NATIVE_PAYLOAD.md),
not the older private table. The [matched Marian clock](MARIAN_POLICY_CLOCK.md)
closed the static-vs-dynamic question for this panel. Use static folded
weights for the latency-oriented resident-base case. For the next
on-demand experiment, [Granite's paired expert projections](GRANITE_EXPERT_PAIR.md)
now pass both native memory envelopes and every full output. Halving actual
reads at identical bytes [reduced mean decode latency by 7.03% / 6.84%](GRANITE_PAIR_CLOCK.md#result-consistent-gains-short-of-the-registered-10-threshold);
the registered 10% mean and p95 gate failed at both budgets. This deployment
comparison is closed; it is not evidence of external superiority.

| Architecture | What the evidence supports | Next decision |
| --- | --- | --- |
| [Dense Mistral](MISTRAL_512_CONFIRM.md) | The unchanged eight-page policy passed the 1% PPL margin vs llama.cpp Q4_K_M on **two** 512-window panels, 32,768 targets each. Worst upper gaps across the two registered block sizes: WikiText +0.271%, [Shakespeare +0.529%](MISTRAL_SECOND_SOURCE.md). [Reduced traffic](MISTRAL_SMALL_BANDS.md) did not always improve latency. Separately, [conventional K-quants under a 2 GiB host cap](MISTRAL_K_CURVE_48.md) delivered token 48 sooner in 8/8 paired runs on two texts, but token 1 later in 8/8. | Compare the **same** quality-qualified progressive candidate against Q4_K_M at the two whole-client envelopes. Do not transfer the conventional codec's clock or claim across-budget external speed superiority. |
| [Classic Marian EN→DE](MARIAN_WMT24.md) | On 256 WMT24++ segments dynamic bought +0.341 chrF2 vs static, not FP32 noninferiority. [Caching selected bands](MARIAN_CACHE_CLOCK.md) reduced free sentence time vs uncached dynamic. Against [folded static](MARIAN_POLICY_CLOCK.md) the same wide dynamic path took 1.953× the free sentence time and 1.904× the matched teacher continuation time. | Report the tradeoff; do not claim a latency or Pareto win against resident static. Independent quality replication needs new documents: all 170 eligible documents are already represented. |
| [Whole Granite MoE](GRANITE_CONTEXT32.md#independent-clock-on-the-corrected-reader) | Same-byte coalescing on 32-position requests reduced mean/p95 by 20.01%/20.34% at 224/288 MiB and 17.90%/17.54% at 384/320 MiB, 16/16 prompt wins in both. In [separate prompt-only workers](GRANITE_SELF_FEED.md) all 256 generated IDs, scores and ordered routers matched the quantized oracle at each cap. | [Q8_0](GRANITE_Q8_CONTROL.md) did not establish joint external quality equivalence. Do not pursue a two-budget 5% H2D gain from W6 replacement alone: [the tight optimistic bound is 3.72%](GRANITE_RESIDENCE_FLOOR.md). Keep external recipe selection and held-out quality closed. |

**Granite tight-budget update:** the [native token-only decoder](GRANITE_NATIVE.md#token-only-full-decoder-the-registered-admission-gate-passed)
now runs both seven-ID histories through all shared layers, live GPU KV,
on-demand expert packets and tied head. All 688,128 quantized-reference scores
and 336 ordered selections matched in each of two separate 384/320 MiB runs.
291 MiB of expert file reads per position, zero expert retention. This is
full-model memory admission and numerical correctness on the two short histories;
no external speed win or new independent quality result.

**Earlier result:** [expanded trained block-0 panel](MIXTRAL_BLOCK0_PANEL.md).
Across 16 preselected contexts at four prefixes, all quantized-reference routes,
hidden and KV passed, and all packet reads were explained by the selected experts
and shared attention. Original versus quantized routing differs even at W8;
the next quality question is where the original gate has a small top-2 margin.
No whole-model or speed inference.

**Earlier result:** [the first trained Mixtral decoder block passed on RTX 4090](MIXTRAL_PRETRAINED_BLOCK0.md).
All four prefixes passed numerical and routed disk-read gates on the four fixed
positions. W6 did not beat W4 on source hidden error for these inputs; no
monotonic or whole-model quality claim.

**Earlier decision:** [verify only the packets a selected expert actually reads](EXPERT_PACKET_AUTH.md).
At identical W6, cache and read granularity, three full-size Mistral expert
opens eliminated the 574 MB synchronous pack scan without changing the
required direct reads, transfer or outputs. Four cold matched pairs beat
fast whole-pack SHA by 17.55–17.92% for two expert calls together; no gain
in the all-hot control. Keep opt-in. Do not extrapolate to full pretrained
MoE latency or quality; those require the scoped Mixtral checkpoint.

**Earlier decision:** [cross-task fixed-total expert placement](MIXTRAL_RESIDENCY.md)
did not pass its primary gate at 16 or 32 slots. Compared with training-only
previous-pair placement, the mixed policy tied or increased test misses;
do not promote it. Preserve the simple control. Next separate the cost of
authenticating a newly selected expert from the packets actually needed
for its precision prefix, at matched cache/read settings.

**Earlier decision:** [complete published Mixtral-Instruct decode routes](MIXTRAL_DECODE_ROUTES.md)
confirm the opening opportunity on both XSum and WMT16. It accounts for
5.89% / 6.14% of cold-inclusive serial opens at two seats per layer; not a
model speedup. Two fixed physical witness sequences saved no traffic. Test
where to retain experts at a fixed *total* weight budget, with cross-task
selection and an equal-budget static baseline, before changing defaults.

**Earlier decision:** [public Mixtral partial routes and matched cold-process clocks](MIXTRAL_CENSORED_TRACE.md)
establish that the premature eviction occurs in genuine prefill routes and
costs time when replayed in our full-size expert fixture. Reversing the same
route did not pass the time gate. No point estimate for generated tokens,
no serving-default change. Separate demand-verification cost and complete
autoregressive traces are still needed; no new checkpoint was used.

**Earlier decision:** [native routed-session protection](MIXTRAL_SESSION_GUARD.md)
is now opt-in. Zero retention separates fewer opens from actual byte savings;
GPU/RAM retention cut direct traffic only on the controlled transitions.
Count the exact two-seat eviction opportunity on request-separated trained
Mixtral routes, then time the complete call including the extra top-2 control
sync. Keep batch prefill and serving defaults unchanged.

**Earlier decision:** [protect current-token expert hits](MOE_ROUTE_REPLAY.md)
passed the full external Sage trace gate and cut actual disk and CUDA copy
bytes at both budgets on a small, synthetic-payload replay. Integrate first
as an opt-in at the native routed-expert boundary; count session opens
separately from weight transfers. Not a local Sage inference or a pretrained
Mixtral result. No serving default, latency or language-quality claim.

**Earlier decision:** [token-adaptive fourth-stage row selection](ROW_REFINEMENT.md)
was better than optimal-on-training static rows in every pretrained Mistral-7B
layer but missed the effect-size gate (0.4373 vs 1.00 percentage points of
local correction energy). Four adjacent tokens needed 24.78 of 32 rows on
average instead of 16 for fixed selection. Do not build this native selector,
retune it on these 64 windows, or treat local energy as language quality.
For MoE the next distinct question is the *actual* trained router's working
set and bytes; equal expert geometry is not a substitute for those weights.

**Earlier decision:** [verified grouped reads under the joint RAM/SSD budget](JOINT_HISTORY.md)
reduced SSD and H2D decode bytes by 57% on a deliberately repeating prompt,
but not at all on the short natural control or the two prospectively selected
16-output WikiText prompts. The 2 GiB 10% follow-up gate failed. Do not enlarge
that timing panel or enable grouping by default on the strength of the repeat.
For MoE distinguish per-token top-2 from the [union of routed experts in a
group](MIXTRAL_CHECKPOINT_BLOCK.md#dört-konumu-gruplayınca-kaç-uzman-okunur).

**Earlier decision:** [second-stage RAM retention](SECOND_STAGE_RAM.md#rtx-4090-sonucu)
preserved the complete dense-verified quantized score arrays. At 4 GiB on
the RTX 4090 it cut warm total reads 8.53% but did not reduce H2D. Four-token
finishes improved by less than 0.4% in two pairs; first tokens got slower.
At 2 GiB the second stage had no seats. Keep it optional. Prioritize a
change that reduces weights moved per emitted token (e.g. actual routed
experts), with separate quality, transfer, TTFT and sustained latency gates.
Neither dense cache placement nor synthetic expert routing is a pretrained
MoE or a GGUF win.

[Exact input-row placement](ROW_EMBEDDING.md) now removes a 500 MiB GPU
table from repaired Mistral and reuses 448 MiB for projection packets.
The single capped W4 pilot passed the predeclared byte and memory gates.
Do not extrapolate the 10.71% warm traffic reduction into a latency or
blind-panel win. The [shared per-forward read cap](JOINT_ROW_BUDGET.md)
now includes direct input rows. The [paired clock panel](ROW_CLOCK.md)
tests latency at equal output; a separate [layer-spread pilot](LAYER_SPREAD.md)
tests whether spare read budget can promote complete layers without violating
the cap or changing the intended numerical calculation.

The [streamed vocabulary head](OUTPUT_HEAD.md#gerçek-üretim-üç-kaynağın-ortak-okuma-tavanı)
extends the same hard cap to a third source. The equal-precision pilot
saved 497.16 MiB of peak PyTorch allocation but reread 250 MiB for every
forward. Reassigning 448 MiB to packet cache recovered the five missing
warm W6 layers at 2 GiB and cut warm H2D by 238.03 MiB at 4 GiB relative
to the streamed-head control. It did not recover cold precision or beat the
resident head on warm H2D. Both new paths passed dense score replay.
Keep resident head as the default; no general accuracy or speed advantage
over GGUF has been shown.

The [matched static W4 kernel panel](RESIDENT_W4.md) changes the optimization
priority: hot/rotating median relative throughput is 0.0345–0.1200×, not
close to 0.85. Test a two-stage, canonical 128×128 specialized CUDA path
against the same inputs, rotation, stock kernels and numerical oracle.
Keep the generic implementation as a control. For actual decode,
`DeviceIo::ComputeChunk` (in `native/src/device_projection.cpp`)
calls `LaunchPacketRows(..., 1, ...)` on a single authenticated stage;
a resident-only prefix=2 specialization cannot change that call. The
[actual single-stage kernel gate](PACKET_KERNEL.md#rtx-4090-sonucu) now
passes: 65.36–65.44% lower summed device time, 5.90–6.64% lower warm token
intervals in the two paired, short Mistral panels. Rollback, scores and
physical H2D traffic match. Keep the default generic. Confirm sustained
latency on separate prompts before changing deployment defaults; the
resident W4 versus ggml gate is still separate and open.

[Blind dense decision (six prompts)](BLIND_DENSE.md): history verification
reduced Mistral-7B response time against serial HARP-Q at both caps with
identical tokens, but hybrid Q4_K_M was both faster and more accurate.
Preserve the blind set for reporting, not tuning; do not claim a dense
Pareto improvement. Exact grouped decode is useful inside the engine;
against conventional offload the research priority is still **fewer
transferred weights per correct output** and stronger low-bit quality.

## Current priority: quality-first, evidence-gated research

The frozen [Mistral group-balanced W4 candidate](W4_GROUP_BALANCE.md) now
passes [disjoint confirmation](W4_DISJOINT_CONFIRMATION.md): 8,192 next-token
targets, PPL 321.98 → 26.44 at equal HARP-Q bytes, 116/128 paired window
wins. It remains behind Q4_K_M (19.14). The [rebuilt W6/W8 suffixes](W4_SUFFIX_REPAIR.md)
preserve this W4 prefix and support adaptive native four-token generation.
Both upper tiers passed the calibration tolerance but got slightly worse
at equal bytes; W8's difference interval lies above zero. Keep the W4
confirmation set closed to tuning. [Independent upper-tier confirmation](UPPER_HOLDOUT.md)
on **4,096 more targets** meets the margin but finds small positive loss
differences for both W6 and W8. Q6_K is ahead. The [two-envelope comparison](REPAIRED_ENVELOPES.md)
measures real adaptive precision history at a 4 GiB read limit instead of
attributing static W6 quality to a W4→W6 run. Both GGUF controls are
faster and more accurate at both caps. [Demand-verified cold
opening](LAZY_OPEN_GATE.md) passed the no-unused-pack-read and TTFT gates,
but regressed warm decode. The [accelerated eager control](FAST_EAGER_SHA.md)
recovers ~89–91% of the original first-token difference. Demand retains a
2.47–2.95 s first-token lead over that control, but the control finishes
four tokens earlier at both budgets and also finishes 32 tokens earlier
under the 2 GiB cap. [One helper sharing authenticated extents](AUTH_WORKER.md)
improved warm median by 14.80–16.60% over **serial demand**, with the same
checks, aligned packet/H2D bytes and logits. The [two-prompt EOS/32
experiment](AUTH32.md) timed all three policies in forward and reverse order
under the 2 GiB cap. Choose no automatic policy from two prompts. The
[same-input GGUF follow-up](GGUF_RESPONSE32.md) favored both conventional
controls on latency and conditional quality; incremental, not bulk, GGUF
scoring reproduced the timed choices. [Causal multi-token verification
with GPU KV rollback](HISTORY_VERIFY32.md) eliminated eight weight passes
on the repeated-text case and none on the other case. The [eight-prompt
confirmation](CONFIRM_EIGHT.md) measured 248 → 218 decode passes, −10.35%
summed completion and a worst-case +0.55% regression, with all 256 response
tokens matched. Three requests saved nothing. Retain as opt-in; these are
not blind test prompts or a win against GGUF. Independent packed-dense
replay matched 376/376 decisions; original-checkpoint agreement on W4
histories was only 213/256. On its own continuations the original offered
22 rather than 30 avoidable weight passes (offline, not a timed FP32 result).
The [blind dense comparison](BLIND_DENSE.md) completed on six prompts with
matched RAM/GPU ceilings and independent scoring on 192 corpus targets.
Q4_K_M was faster and had lower loss than both HARP-Q paths at both caps.
Keep short, nonrepeating or divergent responses; do not tune on this split.
The [transport floor](DENSE_LINK_FLOOR.md) rules out targeting the
4 GiB Q4_K_M warm interval with unchanged W6 bytes and single-token GPU
passes, even with zero compute cost. Prioritize fewer actual bytes per
useful output (conditional computation or reuse) for that envelope. The
2 GiB comparison is not excluded by the same physical test. Do not
generalize warm decode to cold completion.
For a second model architecture, distinguish
[verification cost at expert open](MOE_DEMAND_OPEN.md) from routing and
compute: on the reduced fixture, full-pack preads fell to zero and all
20 outputs matched, but inference weights still had to move. For claims about a pretrained MoE, prioritize
[actual trained expert selection](MIXTRAL_CHECKPOINT_BLOCK.md) rather
than reporting the small synthetic block as a pretrained Mixtral.
The [per-expert byte budget](MOE_EXPERT_BUDGET.md) uses observed router
weights to choose a separate dependency-closed prefix per active expert.
Keep its equal-byte round-robin control and actual source-error comparison;
an executable allocation by itself is not evidence of better quality.
No default switch. Prior W4
results below refer to the old encoding unless stated.

The [fresh paired Mistral study](READ_BUDGET_QUALITY.md) passed its W4
quality threshold but not competitive quality or latency. Reallocating
70 MiB of K/V residuals has now been [executed at equal actual bytes](KV_SHIFT.md).
Calibration passed; separate confirmation missed the consistency gate by
one window. Keep it experimental; no retuning on the confirmation set.
The [real direct-read trace and ordered fio replay](EXTENT_REPLAY.md)
passed the storage-only gate at equal bytes. [Bounded native READV](NATIVE_EXTENTS.md)
now also passed the Mistral end-to-end gate without changing scores. Keep it
opt-in. On the same real W6 extent geometry, [the standalone production
reader including CRC](EXTENT_SERVICE.md) reached 80.36–108.77% of matched fio
bandwidth in four ordered pairs (median 81.12%). This is a storage-service
result, not a replacement for the [measured model-time breakdown](EXTENT_CLOCKS.md).

The [native aligned weight-read limit](ALIGNED_READ_LIMIT.md) now enforces
an explicit per-forward budget before direct I/O. Real Mistral-7B runs at two
host memory limits chose different permitted precisions under the same byte
cap. Independent mixed-history dense replay and Linux block I/O verify what
ran. This is a mechanism result, not a held-out quality or latency win.
Keep the pretrained MoE source and the separate equal-budget quality gate
distinct from this result.

The approved real-model RTX 4090 pilot, C1 calibration, B1 baseline comparison and bounded
C2 representation diagnostic are complete. TinyLlama and Mistral-7B now run on the
native streaming path. The [input-conditioned packet selection experiment](MISTRAL_CAUSAL_SIGNAL.md)
validated the mechanism but not a quality gain. Reject the two-placement prompt classifier;
do not optimize another classifier at the same budget. The [GPU KV intervention](MISTRAL_KV_INTERVENTION.md)
localized a large mean loss to differences in stored prompt values and in downstream layer histories.
Moving identical residual requests eight positions later avoided the large mean loss but
did not establish a general advantage over W4. [Bounded prompt reuse](PACKET_PREFILL.md)
now passes per-prefix/fallback and full-model gates on TinyLlama and Mistral, including
the true eight-token activation decision boundary. It reduces measured short-prompt
TTFT; it does not reduce subsequent single-token decode reads. The [16–128-token
pilot with process launch, conventional hybrid and GPU-resident controls](PROMPT_SCALING.md)
shows exactly that split. At 128 tokens grouped prefill was 6.86× faster than scalar
HARP-Q, but the practical CPU-mmap/GPU Q4_K_M control was much faster and much
more accurate than this HARP-Q W4 representation. No competitive or journal-quality
claim. [Matched client-GPU and cgroup-RAM envelopes](CONSTRAINED_W6.md) now confirm
that the conventional control is still faster under actual host-memory pressure, including
Q6_K vs progressive W6. At fixed 4 GiB host / 2.5 GiB CUDA-client ceilings, an extra
1 GiB of dedicated HARP-Q RAM retention saved exactly 560 MiB per generated token;
weight H2D remained unchanged. [Compact storage at that same envelope](COMPACT_RAM.md)
now saves a further 555,233,280 B/decode token with identical W6 logits; weight H2D
is still 5,294,946,304 B/token and conventional Q6_K remains faster. The
[full-model host/device breakdown](MISTRAL_DECODE_PHASES.md) measures ~2.16 s
in submit/wait (includes direct-path CRC), 1.55 s in host validation, and
0.51 s in source setup per decode. [Stage-bounded source reuse](STAGE_SOURCE_REUSE.md)
reduced warm W6 decode by 13.89% and 13.97% in two matched 4090 pairs with
identical logits and traffic. It remains on-demand and synchronous; no
prefetch or overlap gain has been shown.
The [32-token sustained decode](SUSTAINED_MISTRAL.md) confirms full W6
greedy parity in both envelopes. At 4 GiB host the median was 4.995 s/token
vs 0.293 s for Q6_K. Do not prioritize tighter GPU base-slot packing under
this policy: it could save less than 0.02% of per-token weight H2D even ideally.
An [exact host scale table](SCALE_TABLE.md) now reduces W6 warm decode latency
by 8.49% and 8.08% in matched pairs at unchanged traffic. Use the opt-in
build for future experiments only when its setting is reported in both arms.
Do not count this host optimization as a gain in quantizer quality or routed I/O.
For two ready, independent requests, [reuse of one weight traversal across
two decode rows](INDEPENDENT_REQUESTS.md) halved measured HARP-Q SSD and
weight H2D bytes per emitted token, with separate dense W6 parity. This
is a throughput/first-response tradeoff, not a single-stream gain. Two-sequence
Q6_K was still much faster. Keep batching distinct from the trained MoE
hypothesis: only the latter could avoid reading unselected expert weights.
Keep byte savings, single-request latency and representation quality as separate gates.
The next large-model milestone is the [staged Mixtral block-0 gate](LARGE_MODEL_PILOT.md),
subject to its separate resource scope. The [controlled top-2 adapter](MOE_ROUTING_PILOT.md)
passed seven cases with existing full-size FFNs, an independent dense oracle,
and no unselected expert requests during forward. Global pack verification
still reads across expert boundaries at open. [Independently verified expert
packages](LAZY_EXPERT_PACKS.md) avoid that in the opt-in route: cold first-result
process block bytes fell 63.19% vs the identical 24-matrix flat pack; repeat
traffic did not change. The [complete checkpoint-named decoder pilot](MIXTRAL_CHECKPOINT_BLOCK.md)
now accepts a router from the supplied shard and validates attention, GPU KV
and routed outputs at all prefixes. Reduced fixture passes; the real pinned
first-shard numerical comparison is outstanding.
The intended journal target is SCI/SCIE with Q1 checked by year/category at submission;
publisher identity is not an index or quartile. There is no submission deadline. Additional
hardware is available for later external validation, not required for this initial pilot.

1. **P0 quality control:** pretrained TinyLlama-1.1B, FP16 and fixed prefixes 1–4,
   plus a simple static RTN W4 control. Measure held-out NLL/perplexity and actual v2
   storage bytes. GPU inference initially reconstructs dense FP16 weights: its VRAM and
   latency are explicitly NOT evidence of compressed execution, SSD offload or speedup.
   See `SPEC_REAL_MODEL_PILOT.md` for the frozen small discovery protocol.
2. **P1 representation gate:** repeat on a dense 7B model, larger held-out evaluation,
   and a strong calibrated W4/progressive baseline at matched physical bytes. If low-bit
   quality is poor, investigate multi-prefix calibration/compensation before scheduling.
3. **P2 native integration:** consume the same verified packs without full reconstruction;
   preserve quality parity and account for weights, KV, workspace, metadata and caches.
4. **P3 research mechanism:** test completion-aware residual selection: the existing
   matrix-stage commit contract means an incomplete stage spends bytes without improving
   the output. Compare a completion/deadline/physical-cost objective against fixed prefix,
   memory-only, gain/byte and oracle policies. This is a hypothesis, not established novelty.
5. **P4 publication evidence:** two genuinely constrained budgets, cold/warm and pressure
   workloads, latency tails, ablations, uncertainty, a second GPU/storage configuration,
   and reproducible artifacts. MoE is optional later evidence, not an automatic requirement.

The first pilot is a pipeline/discovery test, not a paper-quality benchmark or a Q1 promise.
Do not tune on its test subset and later relabel it unseen evaluation. Preserve failed results.
Keep the congress concept document separate and free of retrospective experimental claims.

P0 is now complete: `REAL_MODEL_PILOT.md`. Prefix2 PPL rises 69.85% over FP16 and misses
the predeclared 20% triage gate; prefix4 rises 1.73% and passes 5%. Prioritize low-bit error
localization and calibrated multi-prefix/strong-W4 comparison before scheduling optimization
or scaling the same uncompetitive reference blindly to 7B. No thresholds or test data changed.

C1 calibration is now complete: `CALIBRATION_PILOT.md`. Same-format joint/diagonal fitting
reduces p2 PPL by 33.47% / 34.10% against legacy on validation/fresh test, passing the frozen
gate without extra physical packet bytes. It remains 3.33% / 3.78% worse than simple RTN4;
2-bit base quality remains unusable. Keep the candidate opt-in. Next freeze a broader separate
evaluation and strong calibrated W4 comparison, then revisit compensation/base quality before
7B scaling or scheduler work. C1's two observed small subsets cannot be called unseen again.
No GPU-memory or speed gain follows from its dense-reconstruction evaluation.

B1 is complete: `W4_BASELINE_PILOT.md`. Three matched65,536-token calibration samples, original
pinned GPTQ, two RTN controls and all progressive prefixes were evaluated on32,768 targets per
split. The frozen quality gate FAILS: HARP-Q p2 has9.52–9.86% / 11.51–11.87% higher PPL than
same-seed GPTQ4 on validation/test and also misses the grid-RTN tolerance. P4 stays within1.17%
of FP16; p1 is unusable. Larger calibration improves p2 only marginally over the C1 anchor.
The experiment is valid, all20 conditions are retained, and Linux/Mac arithmetic agrees.
This strengthens the priority of a separately specified base/p2 representation-quality study,
not automatic7B scaling or new scheduling. Second-order compensation and useful-prefix
objectives are hypotheses, not a proven explanation or an authorized sweep. Freeze fresh
evaluation before a follow-on; B1 positions are now seen. No compressed memory/speed/Pareto
claim follows from dense FP16 replay. MoE calibration/routing/prior-art risks remain in
`MOE_FEASIBILITY.md`; no new MoE download or implementation is authorized by that discussion.

C2 is complete: `REPRESENTATION_DIAGNOSTIC.md`; frozen scope
`SPEC_REPRESENTATION_DIAGNOSTIC.md`, historical motivation `REPRESENTATION_DIAGNOSIS.md`.
All21 A05 parity checks pass;84 candidate pairs/63 W4 references were frozen before the
RTX4090 teacher probe. Exactly256 rows/projection score all231 local observations. NumPy
FP64 CPU metrics and independent Mac/Linux arithmetic agree;233 tests/smoke/goldens pass
on both hosts and three CUDA hook tests pass. The local gate FAILS for all three candidates:
A10 improves p1 but worsens p2; S05 improves mean p2 but fails p1/no-harm; S10 G1/G2 are
.619749/.933420 but its worst p1/p2 ratios are2.563668/3.282486. These are local MSE ratios,
not PPL, inference speed, useful2-bit quality or matched-byte Pareto evidence.
Balanced levels reduce signed asymmetry in this sample but remain v2-incompatible and
diagnostic-only. No format/default change or probe-driven refit followed. C2 stops here.
The next separate systems slice is the device-resident activation/ownership/stream-event
boundary and real-model native bounded streaming, retaining v2 and quality-parity checks.
Do not let another open-ended quantizer sweep replace the SSD→RAM→GPU objective, or claim
low-bit quality is solved. No new7B/MoE/full-Hessian/PPL experiment is implicitly authorized.

## Research question

Can a single post-training-quantized LLM checkpoint be represented as an always-executable base
plus independently stored residual precision packets, then scheduled across GPU, pinned RAM, RAM,
and SSD according to cache state and per-token deadlines, without giving back the quality gained
from higher precision or stalling on every layer?

HARP-Q expands to **Hierarchy-Aware Residual Progressive Quantization**. The intended contribution
is not “put model weights on SSD”; that problem already has substantial prior art. The research
target is the joint contract between:

1. a successive-refinement PTQ representation;
2. a dependency-aware, direct-I/O-friendly packet format;
3. an offline quality/byte allocator;
4. a runtime policy that turns cache, routing, and deadlines into a realized precision prefix;
5. fused kernels that consume those prefixes without reconstructing a second full model.

## Falsifiable hypotheses

- **H1 — quality:** activation/Hessian-aware residual fitting yields a better prefix quality curve
  than naive residual round-to-nearest at equal serialized bytes.
- **H2 — systems:** physical-I/O-aware packet grouping and prefetch keep read amplification at or
  below 1.2 while overlapping enough SSD→RAM→GPU traffic to improve latency over naive offload.
- **H3 — kernels:** a fused two-stage (nominal 4-bit) progressive kernel reaches at least 85% of a
  matched static W4 kernel on consumer NVIDIA hardware.
- **H4 — adaptation:** under at least two constrained memory budgets, deadline/cache-aware precision
  choices produce a quality–latency Pareto point that static W2/W4/W8 and fixed offload do not.
- **H5 — MoE:** router-aware residual/expert prefetch reduces cold-expert latency without excessive
  wrong-prefetch bytes on Mixtral-8x7B.

Failure of any hypothesis is a valid research result. The implementation must report failed gates,
not redefine baselines after measurement.

## Current executable reference

Runtime status at this plan update: C++/CUDA v2 packet consumption, persistent sessions,
GPU/RAM retention and lifetime/fault correctness are implemented and tested on RTX 4090.
K9 cache timings and the rejected borrowed-validation experiment are recorded in HOST_BASELINE.
These synthetic/matrix measurements are not pretrained LLM quality or whole-model performance.
The new P0 harness supplies that missing quality control without changing native execution.

The Mac reference implementation is deliberately simple and auditable:

- weights use `(out_features, in_features)` layout;
- default tiles are `128 x 128`, grouped along the input-feature dimension by 128;
- four signed-int2 stages approximate `W`, then the exact FP16-decoded residual three times;
- every prefix from zero through four stages can be decoded; executable prefixes 1–4 correspond to
  nominal 2/4/6/8 code bits per padded weight;
- activation MSE, empirical Hessian proxy/error, and optional logit KL measure distortion;
- the container stores a required base and optional chained residuals at 4 KiB-aligned offsets;
- an exact precedence-aware multiple-choice knapsack allocates packet prefixes offline;
- the reference scheduler uses distortion gain, reuse, importance, cache state, transfer time,
  kernel cost, capacity, deadlines, minimum residency, and hysteresis;
- completed runtime service can be supplied as ordered observations; exact service/byte buckets use
  a bounded rolling p95 only after the configured minimum sample count;
- every scheduling event, observation, estimate source, and decision is serialized and replayed
  exactly, while legacy trace v1 remains replayable.

This is a correctness baseline, not the final quantizer. In particular, the current encoder measures
activation/Hessian-aware distortion but does not yet optimize codes with a GPTQ-style second-order
solver. That algorithmic upgrade is part of the research, and no claim should imply it already
exists.

The opt-in `harpq.calibration` module now jointly fits the first two stage codes/scales and
optionally weights the objective with train-only diagonal input energy. The default fitter,
format and native runtime are unchanged. It does not implement full-Hessian compensation or
establish the final multi-prefix algorithm; C1's measured base/RTN limitations remain open.

## Work packages

### WP0 — reference and format (Mac, implemented)

- deterministic NumPy quantize/dequantize/progressive matmul;
- FP16-scale and signed-int2 stage codec;
- manifest, binary index, boot/base/refinement packs, CRC32C and SHA-256;
- missing residual fallback and dependency validation;
- distortion profiler, exact allocator, scheduler trace/replay;
- synthetic Transformer prefix tests and CLI workflows.

Exit gate: all CPU tests pass on Mac and later pass unchanged on Linux.

### WP1 — calibration algorithm (Mac/Linux CPU first)

Compare three encoders under one format:

1. current least-squares residual round-to-nearest;
2. activation-weighted tile/group scale and code search;
3. Hessian-aware sequential compensation with a multi-prefix objective.

The objective must score every useful prefix, not only the 8-bit parent. Ablate tile size, group
size, scale precision, code alphabet, prefix weights, calibration corpus size, and layerwise versus
global allocation. Measure perplexity/task quality and serialized bytes, including scales/padding.

### WP2 — packet planning and I/O model (Linux)

- profile target NVMe, filesystem, RAM, PCIe, H2D, and CUDA copy engines;
- decide tile aggregation from measured latency/bandwidth and 4 KiB alignment;
- introduce a coalescing plan so physical bytes and useful bytes remain explicit;
- registered pinned-RAM ring buffers: correctness slice implemented with fixed aligned slots,
  move-only leases, whole-allocation registration, and fail-closed teardown; capacity/throughput
  tuning remains;
- CPU-only `io_uring + O_DIRECT` correctness adapter: ordinary reads target aligned `PacketRing`
  slots under strict `STATX_DIOALIGN`, bounded queue depth, cooperative cancellation, and explicit
  legacy buffered-only policy; fixed buffers, CUDA ownership composition, and throughput remain;
- validate CRC after reads and preserve base-prefix fallback on late/corrupt optional packets
  (the synchronous buffered `pread` path remains the differential oracle for direct I/O).

### WP3 — CUDA execution (Linux)

- dequantize-plus-cuBLAS oracle: implemented;
- fused progressive GEMV for batch-one decode: correctness path implemented, optimization pending;
- implement GEMM path for prefill/small batches;
- add PyTorch C++/CUDA custom op; the registered H2D-to-compute stream/event edge is implemented,
  while the full model execution DAG remains;
- compare each prefix against NumPy and measure static W4, H2D, and overlap gates.

Arithmetic tolerances are fixed before performance tuning: the FP32 materialize-plus-cuBLAS oracle
uses `atol=rtol=1e-4`, while the FP32 direct-decode block-reduction GEMV uses
`atol=rtol=2e-4`. Any lower-precision or differently accumulated path requires a new declared
contract.

### WP4 — dense integration (Linux)

- adapt Mistral-7B linear projections and model traversal;
- keep a guaranteed executable base placement plan;
- drive residual requests from layer order and measured deadlines;
- evaluate cold start, warm cache, TTFT, inter-token latency, SSD bytes/token, and quality.

### WP5 — MoE integration (Linux)

- adapt Mixtral-8x7B experts and router outputs;
- separate base-expert availability from residual-expert quality;
- predict/prefetch likely next experts and residual prefixes;
- measure router prediction, expert hit rate, wasted bytes, and cold-expert latency.

### WP6 — evaluation and release

- reproduce at least two GPU/RAM budgets for dense and MoE;
- compare static W2/W4/W8, the strongest practical offload baseline, and relevant progressive work;
- publish configs, checksums, small summaries, and scripts without weights or secrets;
- write the paper around supported claims only.

## Historical six-month sequence (superseded)

The calendar below records the original roadmap, not a current deadline or implementation
status. The evidence gates above now determine the order; WP descriptions remain long-term
scope, not assertions that all components are implemented.

| Period | Deliverable |
|---|---|
| Weeks 1–4 | Reference quantizer, metrics, tests, container and claim audit |
| Weeks 5–8 | Multi-prefix calibration objectives, allocator ablations, format freeze candidate |
| Weeks 9–12 | Linux profile, async I/O backend, pinned buffers, physical-byte model |
| Weeks 13–16 | CUDA oracle, fused GEMV/GEMM, PyTorch op, kernel gates |
| Weeks 17–20 | Mistral dense integration and end-to-end baselines |
| Weeks 21–24 | Mixtral router-aware integration, ablations, paper/release |

If the NVIDIA host arrives early, WP2 may start while Mac calibration work continues. Multi-GPU,
Windows, Apple production kernels, server-grade orchestration, and SSD-resident active KV cache are
outside the first six months.

## Evaluation contract

Use `BENCHMARK_PROTOCOL.md`. At minimum report full hardware/software metadata, cold and warm TTFT,
median/p95/p99 inter-token latency, tokens/s, physical and useful SSD bytes/token, H2D bytes/token,
cache hit rate, deadline misses, overlap, VRAM/RAM use, and quality. A “Pareto improvement” requires
matched hardware, model, workload, and memory budget.

Mac CPU/MPS results establish determinism and correctness only. The native Linux host now has
bounded CUDA correctness plus NVMe/`io_uring` capability evidence. The CPU direct-I/O adapter and
measured-feedback trace contract do not by themselves establish fixed-buffer use, SSD-to-CUDA
lifetime safety, runtime bandwidth, overlap, tail latency, model throughput, quality, or Pareto
evidence.

## Principal risks and mitigations

- **Novelty collision:** progressive precision and SSD caching already exist. Maintain the claim
  matrix and frame only the experimentally demonstrated joint mechanism.
- **I/O granularity:** per-tile packets can have catastrophic padding/read amplification. Coalesce
  from measured target-device data and keep physical-byte accounting in traces.
- **Kernel overhead:** four residual launches can erase bandwidth savings. Fuse decoding and
  accumulation; compare against optimized static W4 with identical shapes.
- **Quality at the base:** signed int2 may be too weak for some layers. Permit heterogeneous prefix
  allocation and test alternative alphabets/rotations without breaking the format contract.
- **Scheduler instability:** precision/cache choices can thrash. Minimum residency, hysteresis, and
  deterministic replay make failures reproducible.
- **MoE misprediction:** prefetch can increase bytes and latency. Track wrong-prefetch cost and keep
  the base expert executable.
- **Evaluation leakage:** calibration/test overlap can inflate quality. Freeze dataset splits and
  checksums before final experiments.
