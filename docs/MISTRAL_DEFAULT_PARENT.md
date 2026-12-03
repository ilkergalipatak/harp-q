# Mistral default-allocator parent staging

Follow-up to the [rolling-ticket result](MISTRAL_ROLLING_TICKET.md).
The whole-graph control isolated a glibc penalty on the incumbent;
it did not time individual copies or qualify an early ticket at the
default allocator. Keep WSL physical 4090 GPU 0, existing model and
inputs, no download or new cross-family panel.

**Registered before observing the copy results.** On the unchanged
default B graph time only the original authenticated `bytearray(buf)`
calls; tie every call to its stage, real scratch-object identity,
alternating slot, group row, size, and sequential CPU span. Do not
time a mock copy, add a GPU synchronization or claim allocation
time includes free, device transfer, or SSD. Warm row 4 once;
measure rows 40/41, 16-token prefill + eight teacher-forced decodes
each. Check full scores/KV, guest bytes, GPU/host caps and source
receipts; compare each nine-forward sum to the median of the two
previous default B runs of the *same row*. Interpret the screen only
if both observer changes are within ±10%. Call temporary parent
copies material for investigation only if their total measured
duration exceeds 5% of the uninstrumented request in **both**
histories. It is an optimistic screen, not an achievable speedup.
No time from this profile enters a latency comparison.

**Decision after the copy profile, before the new GPU witness.** Parent
copies did not reach the screen, so do not add staging buffers. Isolate
the outstanding question: can the already-tested early ticket itself
work under the default allocator? Earlier default serial profiles
sometimes incurred non-model guest reads in the first measured prefill.
One concrete observer difference: start the same CUPTI tracer before
the existing warm history, not at the first measured prefill. Do not
add a warm history, pre-read files, modify the graph, drop unmatched
bytes or adjust time stamps. Require 4,032 actual pre-measurement
expands and use only the original guarded measured windows. This is a
prospective intervention on observer initialization, not a claim about
the cause of the prior failures.

Use fresh default S and E scopes with the original real-file faults,
source edge readback, strict physical and whole-graph gates. Only if
both pass, open the previously used 12-cell B/S/E timing plan: >5%
median reduction, ≥6/8 requests and non-worse decode p95 against
each control. Only two internal wins qualify for an independent new
native Q4 panel at matched default allocator settings. A rejected
witness is not a time sample and will not be rerun unchanged.

## Parent-copy result

Default glibc, WSL2/ext4, Threadripper PRO 9955WX, RTX 4090
driver 610.88, PyTorch 2.7.1+cu126, batch one, FP32/TF32 off;
same hybrid precision and active device KV as the previous panel.
Full scores, KV, and original guest ledger matched. Host peak
1,501,556,736 B with zero high/max events, sampled board 2,538 MiB.
Every measured forward made 448 verified base and 448 middle
copies in alternating real slots: 1,174,405,120 + 499,122,176 B
= **1,596 MiB**. These are **in-RAM copied bytes**, not additional
SSD reads or H2D. Terminal copies are metered separately.

| History | Paired default B reference (s) | Observer change | Parent copy time, nine forwards | Share of reference |
|---|---:|---:|---:|---:|
| 40 | 12.108 | +0.20% | 333.61 ms | 2.76% |
| 41 | 12.113 | −0.30% | 320.97 ms | 2.65% |

Mean parent-copy time per decode was 36.50 / 34.31 ms respectively.
The observer passed its perturbation check on both rows. Even
eliminating the entire observed interval under a fixed-trace
assumption does not reach the 5% investigation screen. There is no
evidence here to fund a new host buffer or skip packet authentication.
This doesn't rule out different indirect memory effects.

## Default-allocator physical evidence (not serving clocks)

Both fresh witnesses passed. The tracer captured all 4,032 warm
expands per arm, and warm windows were excluded. Each measured arm
had 2,688 verified terminal copies, 52,876,541,952 device-bound B
over 18 forwards, exactly the incumbent address multiset, all
score/KV identities, and no host high/max events. Peak board 2,552
MiB; charged host 1,531,088,896 / 1,531,232,256 B (S/E).
E began 2,496 of 2,688 tickets early, overlapping the next group's
checks on all 2,496 eligible transitions. 2,453 were already
verified at demand. Serial: zero early, ready, or overlapping.
Mean join wait on terminal-reading decode steps: 196.48 → 27.36 ms;
the overlapping service itself lasted longer (177.85 → 202.72 ms).
These are instrumented observations, not request savings.

The ordinary event-fence CPU stamp alone again cannot serve as a
cross-clock proof (62 S / 190 E device end stamps later than that
marker). In every admitted witness the two actual 32-byte device
edge readbacks matched the leased source, the H2D finished before
release and the two D2H events preceded the consuming expand. No
clock-offset correction. Clocks omit diagnostic readback but keep
the CUDA event synchronize/query before scratch release, with whole
score/KV and resource gates retained. Two passing runs after warming
CUPTI do not establish the cause of earlier intermittency.

For descriptive sensitivity, keep both histories from a process block
together when removing one block or resampling four blocks (all
256 draws). This is not the registered decision statistic, a new
quality panel, or an interval covering deployment environments.

## Uninstrumented internal decision

All 12 fresh scopes and all 72 measured forwards per arm qualified;
same 23,234,347,008 guest B / 5,888 direct calls per request,
2,538 MiB sampled board, no high/max events or OOM. Same HARP
weights, logits and KV; no new quality claim.

| Default glibc, batch one | Median 9-forward sum (s) | Median decode (ms) | Decode p95 (ms) | Peak host (B) |
|---|---:|---:|---:|---:|
| B: existing down loan | 12.176 | 1,272.05 | 1,319.69 | 1,500,696,576 |
| S: terminal ticket at demand | 12.311 | 1,293.69 | 1,343.53 | 1,499,639,808 |
| E: early terminal ticket | **11.244** | **1,122.74** | **1,167.18** | 1,501,184,000 |

E passed **both** registered comparisons: −7.65% median / −11.56%
p95 vs B and −8.67% / −13.13% vs S. Eight of eight requests won
against each. E won all 40 terminal-reading decode positions against
both (mean −153.85 / −174.04 ms). On the 24 resident positions it
won 14 vs B, 11 vs S (means −10.04 / +2.35 ms). Against B the
paired mean change was −153.88 ms prefill and −799.35 ms summed
decode. These are elapsed forward clocks, not time from launch to
text; no claim that SSD bytes or language loss fell.

## Conditional next screen (before the external result)

If the native gate fails, do not sweep packet layouts on these
eight clocks. Ask one specific question using existing records only:
could earlier reads of **all 32 already-required same-layer down
projections on cold prefill**, including first-use host/GPU cache
fills, justify a new physical probe? Never credit decode savings.
Reconcile the previous foreground service times, previous H2D and
same-buffer ownership, and current E's observed prefill extents and
parent-proof windows on rows 40/41. Charge one window per layer:
the smaller of original checked service and current first-base-end
to last-middle-end; do not add overlapping clock intervals across
traces. Reject as a next intervention if even this cross-trace proxy
fails to exceed 5% of E on either request, or if fresh E's decode
p95 is worse than native (a prefill-only change does not repair
that). A passing opportunity is **not** a claim of contemporaneous
service, DMA lifetime proof, actual speedup, or permission to
speculate beyond the current layer. If the primary native gate
passes, prioritize independent replication, not another tuning pass.

For a second-budget replication, keep weights, layer policy, measured
positions and the native binary fixed. Register a **different enforced**
memory envelope first; choose native offload count and both engines'
cache sizes using resource-only probes, not by selecting the fastest
timing on the test histories. Freeze paired inputs disjoint from this
clock panel, process order, warm/cold rules, and the same three timing
thresholds before opening any measured clocks. A new native offload
count needs its own full-score reference. Report actual high/max events,
board peaks, guest IO and CPU thread counts; equal caps are not equal
consumption. Do not transfer the archived quality interval to a different
numerical endpoint or treat re-timing these eight rows as new language data.

## Fresh external result: faster on 8/8, below the 5% threshold

Eight new cold-checked llama.cpp b6000 Q4_K_M processes (14/33 layers
on GPU, eight CPU threads) interleaved with four new E processes, two
histories per E process. Both used default glibc, 1,472/1,536 MiB
host high/max, no swap and a 2,560 MiB sampled board limit. These are
new runs on the **same development histories** (40–47), not new prompts.

| Engine | Median nine-forward sum (s) | Decode median / p95 (ms) | Mean guest B/request | Peak charged host (B) | Peak sampled board (MiB) |
|---|---:|---:|---:|---:|---:|
| HARP-Q E | **11.270** | **1,121.44 / 1,174.95** | 23,234,347,008 | 1,499,869,184 | 2,538 |
| llama.cpp Q4_K_M | 11.819 | 1,162.14 / 1,206.89 | 22,003,501,056 | 1,545,756,672 | 2,370 |

E won **8/8** requests, median **−4.64%**, pooled decode p95
**−2.65%**. Two of three timing conditions passed: the rule requires
**more than** 5% reduction in median nine-forward time. **Do not promote
this as a registered external win.** Removing one two-history process
block at a time leaves reductions of 4.52–4.76%, none above 5%.
The descriptive middle 95% of 256 whole-block resamples is
[−5.34%, −4.10%]; it does not override the rule or establish a
population interval. Internal resampling intervals remain negative
vs B [−8.45%, −7.24%] and S [−8.81%, −7.95%].

The paired mean saving was 575.15 ms/request: 153.83 ms in prefill and
421.32 ms over eight decodes. E won 54/64 decode positions: 30/40
with an actual HARP terminal read (mean −18.33 ms) and 24/24 without
one (−109.90 ms). This split is descriptive, not a policy assigned to
native. E's repeated nine-forward sum averaged 27.44 ms longer than
its internal run. **More**, not fewer, guest bytes than native, and
168 MiB higher sampled board peak. Host charge was lower for HARP.
Across all scopes: no max/OOM events; E had no high events, native
had 2,641,312 high events. This is behavior at the enforced limits,
not an equal-pressure comparison. Neither guest byte count measures
physical NAND. HARP clocks include cache transitions and argmax,
native clocks stop at forward/sync. No load-to-text TTFT, free
generation, concurrent-serving or cross-model claim.

All timing cells matched their own archived full score files; HARP's
active KV matched between HARP arms. Engines did **not** have identical
outputs. The linked [72-target quality pilot](MISTRAL_FRESH_VERIFIER.md)
is still PPL 22.256 HARP vs 21.795 Q4 (+2.12%, descriptive paired 95%
[−2.18%, +6.37%]; 68/72 top-1 matches). Not fresh quality evidence or
a +1% noninferiority result for this serving panel. The separate
[256-window fixed-endpoint quality test](MISTRAL_LANE_TAIL_RESIDENCY.md)
passed its +1% margin but used an untimed no-KV graph. Keep the
publication reserve closed.

## Conditional cold-prefill screen: fund an ownership probe only

Both histories satisfied the registered **opportunity** screen. For
each, 32/32 old down-projection uploads fit their checked ownership
windows and the new E prefill read the same 32 required extents:
16 first-use GPU fills (649,592,832 B), seven host fills (261,488,640
B), nine transient uses (388,104,192 B). No assumption of future-layer
demand. Fresh E decode p95 was not worse than native.

| History | Checked service, prior trace | Sum of per-layer minima across traces | 5% of matching unprofiled E request |
|---|---:|---:|---:|
| 40 | 724.01 ms | 664.16 ms (5.94%) | 559.13 ms |
| 41 | 720.59 ms | 652.61 ms (5.76%) | 566.16 ms |

This is **not** 653–664 ms saved. Next: one new instrumented E
cold-prefill witness, still on GPU 0 with no new weights. Timestamp
the read, hash, actual cache admission and final consumer/copy before
scratch reuse, for each of the 32 down projections in the **same**
prefill; reconcile file extents, bytes, H2D, scores and active KV with
E. Reject an ambiguous ownership or lifetime before changing the
scheduler. Only after a qualified probe compare existing E with
serial-at-demand and early same-layer variants at equal budgets.
No new Marian/Granite promotion from this panel.

## Reproduction

Use the existing sealed environment from [the rolling study](MISTRAL_ROLLING_TICKET.md#replay),
with `WV` still pointing to its accepted, fixed-allocator leaf.
Set `PC` to a **fresh child** of WV and stage this study's drivers,
auditors and pure modules there. Run in that directory:

```sh
bash launch_parent_copies.sh
bash launch_default_ticket.sh witness
bash launch_default_ticket.sh clock
(set -C; "$py" "$WV/analyze_rolling_phases.py" > phases.json)
```

The three steps are gated: reject rather than time an unqualified
witness. Check the copy screen before selecting a staging change.
The default launcher unsets glibc mmap/trim/arena overrides and
`GLIBC_TUNABLES` in the measured process. Do not use the older
fixed-threshold launcher for this experiment. Only after both
internal comparisons pass, run `"$py" external_group_lookahead.py
default-launch` and create `external-phases.json` from
`"$py" "$WV/analyze_wave_external.py"`. Finish by recording
`"$py" summarize_default_panel.py` in `summary.json` with
noclobber and replaying the audits. No overwrite or redownload.
On the observed external fail only, write `"$py" screen_cold_down.py`
to `cold-down.json`. Run `bash replay_default_ticket.sh` and reproduce
the summary and conditional screen into `cmp` with shell pipefail.
All matched byte-for-byte on WSL. The [45 SHA-256 identities](evidence/mistral-default-parent.sha256)
pin source, original traces and compact outputs; use `sha256sum -c`
in the private `parent.kTHyEV` leaf, not the public repository.
Mac: 1,910 Python tests discovered (38 explicit skips), 15 native
tests executed, 20 explicit platform skips; demo passed. WSL:
three new portable regression tests passed; physical GPU evidence
above is separate. GPU 0 after release: 0 MiB, 0% sampled.
