# Mistral MC1: can two ready requests share one authenticated acquisition?

This is a physical **equivalence and traffic** experiment, not a clock.
The failed final-history rank checks in the [midpoint
replication](MISTRAL_MC1_REPLICATION.md) still stand. Use the two
previously sealed row-256 requests to compare each lane with its own
MC1 physical result. This is not an independent quality panel.

Use the unmodified quality-admitted MC1 down pack/kernel, original static
placement, grouped up pages, and original CUDA arithmetic in all arms.
No MB1, host-side decoding, new weight cache, or speculative page union.
Provide only the first 16 IDs, generate up to four greedy tokens or EOS
per request, and keep separate growing GPU KV. Compare serial (warm cache
retained between requests) and paired (one mandatory acquisition per
projection, both lanes compute, optional pages selected and paid separately).
Order: at 2 GiB serial then paired (Wiki, play); at 4 GiB paired then
serial (play, Wiki). WSL2 GPU 0, no swap, unchanged GPU allocator ceiling.

Require every 32,000-word score row, greedy emission and ordered
page list to be bit-exact to the isolated physical control. Reconcile
all 224 mandatory matrix acquisitions and the 32 actual MC1 computations
per active lane and forward with the registered W6/W8 depths. Audit
per-request optional reads, embedding bytes, guest read counters, identical
compressed slot budgets and private GPU KV. Advance the reuse hypothesis
only with both file and H2D bytes reduced at both caps, no skipped work,
and unchanged optional/embedding bills. No speed claim from this run.

**Result: sharing passed on the physical 32-block model at both caps.**
Each request emitted four greedy tokens. All 19 processed positions per
request (38 across both): 1,216,000 FP32 score words and 1,216 ordered
layer page selections exact in each arm. Each arm actually executed 256
MC1 lane projections; the mandatory 224-matrix traversal was acquired
eight times serially and four times when paired. These are two prompts,
not four independent cohorts. MB1 was not enabled.

| Host RAM, no swap | Requested weight/row file B serial → paired | Submitted H2D B serial → paired |
|---|---:|---:|
| 2 GiB | 31,156,912,128 → 17,503,404,032 (−43.82%) | 33,342,406,656 → 18,375,032,832 (−44.89%) |
| 4 GiB | 18,710,052,864 → 12,169,035,776 (−34.96%) | 33,342,406,656 → 18,375,032,832 (−44.89%) |

Optional pages (2,350,907,392 B) and embeddings (311,296 B) were
unchanged. Guest process read counters equalled requested file bytes
except 2 GiB serial (31,174,955,008 B, +18,042,880 B); these are not
physical NVMe/NAND counters. Torch reserved peaks were 1,723,858,944 B
serial and 1,725,956,096 B paired (+2 MiB workspace, not total VRAM).
Hardware: WSL2/ext4, RTX 4090 GPU 0, driver 610.88, PyTorch 2.7.1+cu126,
fixed eight CPU threads, empty packet caches at start, no unreported
weight warm-up or timing study. Previous rank failures remain failures.

Reproduce in a fresh output directory with the registered WSL assets:
`scripts/launch_qcompact.py down-free4 … --down-study DOWN --mc1-midpoint
--two-ready qualify --quality-panels WIKI_IDS PLAY_IDS`. Seal all four
scopes' start/end/stream/result JSONs. Run `scripts/audit_two_ready.py
PANEL_ROOT STUDY RECEIPTS_SHA --mc1-down DOWN` with the eight lane
archives; Mac reproduced the WSL report byte for byte. [Evidence
pins](evidence/mistral-mc1-two-ready.sha256).

### Follow-up: a genuinely late second request

Freeze this arrival policy before a delayed GPU run. The parent releases
the second 16-ID prompt **after receiving the first request's second
emitted token**, never before. Serial finishes the first request before
serving the second. Sharing lets the second catch up (its prefill and
first decode); only equal-position remaining decode calls may share
mandatory packets. No forecast of later tokens, no shared KV, no
optional-page merging. Queue delay for the first request is possible.
Same four emissions, orders, caps and physical references as above.

Before implementation, replay the complete horizons and all five release
offsets (0…4) on sealed traffic receipts. One cold traversal; the rest
warm. Keep all private bytes. Require offset 0 to reproduce physical
simultaneous and offset 4 to reproduce warm serial exactly; advance the
fixed offset 2 only if modeled reductions in both requested file and H2D
payload are at least 10% at both caps. No selecting a better release
offset. Require an actual two-message parent/child exchange and physical
verification before reporting results for late arrivals.

**Traffic replay passed before the late GPU run.** All four physically
observed endpoints were reproduced exactly. At offset 2 the four warm
traversals saved by simultaneous sharing become two. Conditional on
both original trajectories staying exact, estimated pair file reads are
24,330,158,080 B at 2 GiB and 15,439,544,320 B at 4 GiB (−21.91% /
−17.48% versus serial); H2D is 25,858,719,744 B (−22.44%) at both.
The first request may wait while the second catches up. The replay
contains no actual release, latency or throughput measurements.
`scripts/screen_mc1_delay.py PANEL_ROOT DOWN` first re-audits all four
physical workers; the five-offset output is byte-identical on both hosts.

**Measured late arrivals on GPU 0:** both parent/child exchanges and both
policies passed at both caps. Only after receiving lane 0 token #2 did the
parent write the second prompt. Each worker acknowledged the exact frame
digest before proceeding. Paired active lanes were 0, 0, 1, 1, both, both:
six mandatory traversals vs eight warm serial. All 256 MC1 projections,
1,216,000 score words, 1,216 ordered layer selections and eight emitted
IDs per arm were retained. Guest read bytes equalled requested bytes in all
four delayed runs; these are not physical NAND bytes.

| No-swap host cap | Requested file B serial → paired | Submitted H2D B serial → paired |
|---|---:|---:|
| 2 GiB | 31,156,912,128 → 24,330,158,080 (−21.91%) | 33,342,406,656 → 25,858,719,744 (−22.44%) |
| 4 GiB | 18,710,052,864 → 15,439,544,320 (−17.48%) | 33,342,406,656 → 25,858,719,744 (−22.44%) |

Both byte predictions matched exactly. Same two inputs, so this adds an
arrival intervention, not independent language evidence. No latency gate
or clock. Append `--delay-second` to the launch above and `--delayed` to
the audit. The Mac audit rechecked the actual frames, scores and ledgers
and reproduced the WSL result byte-for-byte.

### Prospective delayed-pair latency clock

Use only the unchanged MC1 pack, fused worker, two previously qualified
prompts and the delayed four-token protocol. Do not read timing values
from the qualification traces to choose margins. Require the pinned
`late-v1/verified.json` and its fresh recomputation against the original
four receipts before a new measurement. No more weights or data.

At **each** 2/4 GiB host cap, run four fresh services with the existing
`two_ready.schedule(True)`: serial/paired/paired/serial at 2 GiB and
the reverse at 4 GiB; reverse prompt order in the second half. Keep
thread count, GPU 0, engine cap, warm service start at READY, empty packet
caches at READY and no inter-request flush. Freeze the second release
after the first lane emits token two, including the actual second write
and acknowledgement; never calculate the second request's latency from
READY. Use parent monotonic receive timestamps for all token emissions:
lane 0 starts at READY, lane 1 at the start of its real second write.
Report makespan, both lanes' TTFT, completion and individual post-first
token gaps. In particular report the first lane's token-2→3 stall.

Pair within cap and prompt order. Require identical tokens, scores,
ordered page selections, unchanged private traffic and the registered
8→6 mandatory traversals for every pair. Advance a **systems pilot**
only if paired makespan falls by at least 10% at each cap (ratio of
means), both order-matched pairs improve in each cap, and mean first-lane
completion regresses by no more than 10% at either cap. Report each
component even if the joint gate fails. No single-client latency,
population p95, independent quality or external-engine superiority claim.

### Result: both requests finish sooner, but the first request waits for the second

All eight fresh WSL2/ext4 GPU 0 workers finished. RTX 4090, driver
610.88, eight CPU threads, eager FP32 activations, 1,728 MiB Torch
allocator ceiling, 2/4 GiB no-swap host caps; two independent 16-ID
prompts, four generated tokens each. Timing starts at model READY;
packet caches empty for the first traversal, no flush between requests.
Input and output equality passed: all token IDs, 1,216 ordered layer
selections and 1,216,000 score words per worker matched the qualified
physical references. Actual mandatory traversals 8→6. Requested file
bytes fell 21.91% / 17.48% and submitted H2D bytes fell 22.44% at
both caps. These are not physical NAND counters.

Seconds; means of the two prompt orders at each cap, serial → shared:

| Host cap | Both finished | First request finished | Second request finished, from arrival | First / second TTFT | First request token 2→3 |
|---|---:|---:|---:|---:|---:|
| 2 GiB | 24.867 → 21.556 | 15.531 → 21.556 | 13.115 → 9.738 | 9.781 → 9.813 / 7.519 → 3.919 | 1.871 → 7.790 |
| 4 GiB | 22.924 → 20.066 | 14.671 → 20.066 | 11.305 → 8.341 | 9.917 → 9.981 / 6.706 → 3.514 | 1.508 → 6.710 |

Both order-matched races improved at both caps; mean makespan fell
13.31% / 12.47%. First-client completion **regressed 38.80% / 36.77%**
against the preregistered 10% ceiling. **The joint gate failed.** The
increase in the token-2→3 interval accounts for 5.919 / 5.202 seconds,
98.2% / 96.4% of first-client excess time. This is measured waiting in
the equal-position schedule, not attribution to any one CUDA or SSD
operation. Do not promote catch-up sharing for latency-sensitive service.
The experiment has two prompts; do not turn the individual token gaps
into a population p95. No Q4 client ran in these clocks.

WSL `two-ready-mid-v1/clock-late-v1`. [Evidence hashes](evidence/mistral-mc1-two-ready.sha256).
Reuse the qualified launch command with `--delay-second --two-ready clock
--pair-gate LATE/verified.json QUAL_SHA`. Seal all 32 worker receipts.
Replay both the original physical audit and the separate client-time
decomposition:

```sh
python scripts/audit_two_ready.py PANEL_ROOT CLOCK_DIR RECEIPTS_SHA --mc1-down DOWN --delayed --gate QUAL_SHA
python scripts/mc1_late_service.py CLOCK_DIR VERIFIED_SHA
```

Mac rechecked the full score arrays and original parent timestamps;
both reports matched WSL byte for byte. 1,371 WSL tests, no skips.

### Separate candidate: share the current weight, not the token position

Keep the same second write after token two. When both requests are
ready, serve the next real query of **each** in the same weight
traversal, even when sequence positions or query lengths differ. This
would replace two catch-up-only traversals before the first client's
next token with two shared traversals, leaving the second client's last
two traversals private. No new precision, weights, prompts, speculative
reads, token padding, widened caps, cache merger or wall-clock claim.

First verify from the eight sealed clock tapes that this regrouping is
causal, preserves each lane's actual tokens, private ordered fetches
and independent KV lengths, and prices exactly the qualified shared
file/H2D bill at both caps and both orders. This is a conditional
traffic screen: it does **not** establish numerical equivalence or
latency. If it passes, qualify an unpadded mixed-shape GPU path against
each original serial score bit and ordered selection; the two shared
steps have query lengths (1,16), then (1,1) with different KV offsets.
Only a fully qualified path may have fresh clocks with the unchanged
10% makespan and 10% first-client completion gates.

**Conditional traffic screen passed** on all eight sealed parent tapes.
Mac and WSL produced identical replay JSON. Mixed step 3 consumes a
1-token query with 17 old KV entries in lane 0 and 16 input IDs with
empty KV in lane 1. Step 4 has one query each and past lengths 18 and
16. Both finish with 19 KV entries. Keeping the two serial trajectories
unchanged costs 2,350,907,392 private refinement bytes and 311,296
embedding bytes per pair. Predicted file bytes (2/4 GiB) remain
24,330,158,080 / 15,439,544,320; H2D remains 25,858,719,744 at both.
No extra I/O saving over catch-up is predicted: the proposed change is
*when* the shared weight is used. `scripts/screen_mc1_mixed_position.py
PANEL_ROOT CLOCK_DIR DOWN` also re-audits the parent clock before
pricing. The original equal-position worker did not execute these
steps. The following separate run tests them physically.

### Mixed positions: physical equivalence passed; first-client clock still failed

Eight qualifying and eight fresh timing scopes on the same WSL2/ext4
RTX 4090 GPU 0 (driver 610.88, PyTorch 2.7.1+cu126, Transformers 4.51.3).
Same 16-ID prompts, four emitted tokens each, real late arrival, eight
CPU threads, zero swap, READY start, cold packet slots on first use,
1,728 MiB Torch ceiling and counterbalanced orders as above. No new
model, external Q4 run or extra weight cache. Each active lane uses
its own attention mask, RoPE positions, trained norms and KV tensors.
The worker acquires each mandatory projection once and executes it at
each lane's real query width; it never pads the 1-token query to 16.

All 16 scopes matched the serial reference in every one of 1,216,000
score words, 1,216 ordered layer selections and eight emitted IDs per
scope. Every paired run witnessed the same two private query/past/key
lengths at **all 32 layers**: (1,17,18) with (16,0,16), then (1,18,19)
with (1,16,17). Mandatory traversals 8→6. File bytes fell 21.91% /
17.48% (2/4 GiB), H2D 22.44% at both caps, exactly as predicted.
Guest read counters equalled requested bytes in all eight clocks; no
claim about physical NAND reads. Torch peak reserved: 1,723,858,944 B
serial and 1,728,053,248 B mixed (+4 MiB, **not** whole-device VRAM).

Seconds; serial → mixed; means of the two orders:

| Host cap | Both finished | First finished | Second finished, from arrival | First / second TTFT | First token 2→3 interval |
|---|---:|---:|---:|---:|---:|
| 2 GiB | 24.643 → 21.214 | 15.488 → 17.508 | 12.759 → 9.513 | 9.803 → 9.668 / 7.306 → 3.861 | 1.798 → 3.861 |
| 4 GiB | 22.710 → 20.137 | 14.524 → 17.036 | 11.210 → 8.552 | 9.813 → 9.860 / 6.634 → 3.738 | 1.507 → 3.738 |

Both prompt orders improved makespan at each cap; mean −13.92% /
−11.33%. First-client completion **regressed 13.05% / 17.30%**: both
miss the 10% ceiling. First-client token 2→3 still incurs 2.063 /
2.231 extra seconds while the arriving prompt is processed. Do not
promote the policy on the joint gate. The earlier catch-up run's
+38.80% / +36.77% first-client cost is context, not a randomized
head-to-head speedup against mixed positions. These two prompts do
not establish a latency distribution or that adaptive selection was
necessary for the sharing benefit.

WSL `two-ready-mid-v1/mixed-qual-v1`, then its child `clock-v1`.
Append `--mixed-position` to the delayed launch, with the new physical
qualification pin as the clock gate. In each fresh study seal the 32
receipts, both lane archives per scope and `mixed-screen.json`.
Append `--mixed` to the delayed auditor, then run
`scripts/mc1_late_service.py` on the new clock. Mac and WSL reproduced
all three reports byte-for-byte. [Evidence hashes](evidence/mistral-mc1-two-ready.sha256).
The [same-pack static control](MISTRAL_MC1_STATIC_CONTROL.md) separates
the next precision-policy question from this scheduling result.
