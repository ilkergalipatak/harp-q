# Full Mistral: renewed scratch, 16-history verification and two-period clock

The [startup scratch handoff](MISTRAL_WARM_OWNERSHIP.md) is applied to
**all three** HARP paths, not just the candidate. The older eight-history
study of the original engine [failed its registered decode-p95 gate](MISTRAL_COLD_LOAN.md).
Preserve that result independently of this experiment.

## Endpoint admission completed

The SSH-attached sweep exited **0** and regenerated its aggregate
byte for byte. Eight two-history blocks (fixed development rows 48–63)
in 24 distinct RTX 4090 GPU-0 scopes: incumbent, cold read at demand,
and early cold read. Per path there are **144 measured-position forwards
for numerical verification** (16 × [one prefill + eight decode]), in
addition to the independent warm history. All raw full-vocabulary scores
and active KV identities matched by position across paths. Measured
per-history direct-read bill 23,234,347,008 B / 5,888 calls, accounted
H2D 26,438,270,976 B, unchanged. No high/max events. Across all scopes
the largest sampled board use was **2,538 MiB**, highest charged host
**1,441,636,352 B**. These are not speed or external quality results.
They do not measure physical NAND reads. No new inputs or weights
were downloaded.

The successful leaf is `renewed-ssh.g5bp52` under `first-loan.s12imq`.
The failed detached admission in `renewed-qualification.tLDfNJ` remains
part of the record. The [receipt hashes](evidence/mistral-renewed-clock.sha256)
are relative to `first-loan.s12imq`.

## Timing protocol

Fixed panels: `renewed-clock-p0.lgibl9` and `renewed-clock-p1.ea8sWK`.
WSL2/ext4, GPU 0 only, RTX 4090, full Mistral-7B-v0.1 hybrid,
FP32 with TF32 off; batch 1, default glibc; cgroup high/max
1,472/1,536 MiB, no swap; board ceiling 2,560 MiB. Warm row 4 is never
timed for the analysis. Request-local caches reset; active KV remains
on GPU. Each measured request is a 16-token prefill plus eight
teacher-forced single-token steps. Timed `ns` are the original
synchronized forward intervals; not disk-only time, TTFT including
startup, or free-generation throughput.

Use the [previously frozen input/arm schedule](MISTRAL_COLD_LOAN.md):
two periods × eight two-history blocks × three fresh processes,
48 cells total. Reverse block order, within-block arm order and the
two history positions in period two. Join by actual history ID, not
file position. Verify every new score vector and aggregate KV hash
against the qualified history before using its clock. Reject duplicate
scopes or changed bytes, cache ownership, warm endpoint or limits.
No reuse of the qualification timings; do not pool periods.

* **Prefill:** median reduction >15%, at least 12/16 paired wins and a
  positive median paired saving in **each** eight-history half.
* **Whole request:** median nine-forward sum reduction >5%, at least
  12/16 paired wins, and non-worse pooled decode p95 over 128 positions.

Each criterion must pass against **both** controls in **each** period.
The two decisions are separate. No intermediate speed comparison is a
result. A prefill-only win does not qualify a new native comparator,
another model family or a publication claim.

## Recovery and replay

In the period-zero leaf, check `terminal.status` (if present), actual
PID from `supervisor.pid` and its cwd, `plan.tsv`, `checked.tsv` and
`clock.log`. A fresh cell which fails validation stops the schedule;
never rerun because an observation connection expired. The period
trees are immutable. From period zero with the pinned parent
environment, `QO` (ownership leaf) and `P1` (period one), use
`bash launch_renewed_clocks.sh replay` for offline verification of all
48 cells and exact `report.json` bytes. No successful report means no
two-period latency claim.

**Actual decision: stopped, not a timing result.** The very first
period-zero incumbent process produced all 27 score and KV pairs
identically to its own independent endpoint, and read exactly the
expected bytes on rows 48 and 49. It had **1,714 memory.high events**,
peak 1,544,028,160 B (versus 1,441,456,128 B for the matched qualification
scope), no max/OOM, board 2,538 MiB. Row 4 had 325,435,392 B of excess
process guest reads over the model ledger; the two measured histories
had zero excess. This does not establish the file/source of those bytes.
Worker exit 0, panel exit 1, zero admitted timing cells. Its latency
was not used. Do not rerun this rejected panel or relax its high-event
gate. Full correctness in a previous session did not guarantee resource
headroom in this one.

## Separate development-only adaptive RAM resource pilot

On old warm row 4 only, compare static full retention, static zero RAM
retention and adaptive retention under the same cap, new startup scratch,
stock rotary, fixed GPU cache and unchanged numerical graph. Six fresh
resource scopes, full/adaptive/none then reverse. All three read every
required extent and verify it before use. At the first demand for each
of the 29 eligible extents, retain the bytes iff sampled cgroup
`memory.current + extent_size + reserve <= memory.high`. Reserve is
48,168,960 + 7,471,104 B (largest live common projection plus the
existing two-slot pipeline), fixed from graph dimensions. Fixed controls
also sample the same counter but ignore it. Refused extents stay
ineligible for that request and are reread when used; never evict KV.
Replay actual sampled charges and require exact kept names, actual
per-step common-file reads, original full scores/KV and H2D bill.
Report model read bytes separately from process guest IO. This is not
a repeat of the rejected timing experiment.

Resource-screen gate: both adaptive scopes must have zero high/max,
fit the registered caps and retain something (fewer model reads than
zero cache); at least one must actually refuse an eligible extent to
demonstrate adaptive behavior. Full/zero control pressure is reported,
not normalized away. No latency superiority or promotion to external
engines follows from this screen.

All six scopes produced the original nine full-score vectors and KV
identities; accounted H2D 26,438,270,976 B and board 2,538 MiB in all.
The two adaptive scopes kept **0/29** and **29/29**, respectively; zero
high/max in each. The first observed charge was fixed at 1,493,405,696 B
over all 29 decisions. The second trace ranged from 1,022,074,880 to
1,413,718,016 B. Same algorithm, different memory observations. Full
controls had 1,263 and zero high events, empty controls zero and zero.

| Actual retention | Model direct reads per nine forwards | Direct calls | Bytes retained |
|---|---:|---:|---:|
| 29 (full) | 23,234,347,008 B | 5,888 | 400,490,496 B |
| 0 (none) | 26,438,270,976 B | 6,120 | 0 B |

Missing 400,490,496 B on eight decodes cost **3,203,923,968 B** (232
calls), not additional H2D. This is a direct-read bill, not NAND
traffic. The exact per-extent trace and all six receipts replayed
byte-for-byte (`7c30952166f1b99cefe7eb6d9878cace52070b36a72db496ec54d75abd5d4355`).
**Resource screen fails**: the first adaptive scope did not read fewer
model bytes than zero cache. Do not treat the two adjacent processes as
having identical ambient file charges, or time the failed policy.

Next physical question: is the 48,168,960 B common scratch allowance
actually unbacked when the policy makes each decision? Keep decisions
unchanged. On row 4 only, query full-page residency of the live extent
in the exact request-private scratch and of all four stable parent
slot mappings in two new scopes. Evaluate a *shadow* inequality at each
recorded charge, discounting resident common scratch only and preserving
the full 7,471,104 B parent guard. Never sum hypothetical independent
grants into an alleged feasible cache or a speedup. If the observations
do not distinguish the policies, that is not grounds to implement
the shadow policy as a faster runtime.

**Physical result.** Both independent resource witnesses completed. At
58/58 decisions (29 per scope), the entire 48,168,960 B live common
span and all 7,471,104 B of parent slots were resident. Actual and
shadow decisions differed **0/58** times. All eligible objects were
already kept in both runs; scores/KV and the original H2D bill were
exact, sampled board 2,538 MiB, zero high/max events. Host peaks
1,437,646,848 / 1,437,425,664 B. These were not reproductions of the
earlier no-retention high-charge process. Residency in a later
process is not evidence of residency in the earlier one. The independent
audit (`audit_host_reserve.py`) reproduced its result byte-for-byte.
Do not implement the shadow policy on this evidence.

## Matched starting charge: separate resource-only experiment

Freeze four development row-4 processes: adaptive/none, then none/adaptive.
The only intervention is private anonymous memory faulted in once, just before
the first retention decision. Target 1,200 MiB cgroup charge; at most
256 MiB of private pages; after charging, require ±8 MiB of target.
Keep pages alive across all nine forwards; change no system-wide caches,
model weights, KV, resource ceilings, or admission policy. This matches
the **first** charge, not the subsequent trajectory. Reject initial
states too high/low for this fixture; no retries or tuning of target.
Check identical quantized full scores/KV, actual reads/H2D, board limit,
and zero high/max/OOM. A pair must start within 8 MiB of each other.
Success requires strictly partial retention and fewer model bytes than
zero cache in **both** periods. Stop on resource/fixture failure. Do not
measure speed, claim steady-state pressure, or open another model family
on this evidence. Raw reports and source hashes remain under the WSL
experiment leaf; successful replay uses `audit_fixed_headroom.py report`.

**Closed without an admitted pair.** In `elastic-host.6Bw2ZE/fixed-start.OXmXmj`,
GPU 0 reached the first eligible adaptive extent with cgroup charge
**1,543,467,008 B**: just **36 KiB below memory.high** and 285,175,808 B
above the fixture target. The fixture correctly refused **before allocating
any pressure pages** or admitting any extent. Scope/launcher exit 1;
661 high events by scope exit, max/OOM zero, peak 1,544,028,160 B, board
peak sampled before exit 2,212 MiB. No completed forward receipt,
zero control processes started, zero valid paired results. No retry.
This localizes the obstacle to *at or before first eligible retention*
in this execution (partway through prefill), not specifically to model
initialization, a particular library, a physical SSD or an allocation.

**Next discriminating test:** on old row 4, attribute the cgroup charge
in the interval from process entry through the **first eligible** read:
separate anonymous, file-backed and kernel charges at startup, after
runtime/model setup, at prefill entry, and immediately before first
retention. Pair with process RSS, owned mappings and the actual
direct-read ledger; do not add overlapping counters. Stop after that
first extent, no extra pressure or changed threshold. A smaller native
setup/earlier scratch release is worth implementing only after a
specific avoidable owner is identified. Do not select low-pressure runs
after the fact to qualify the timing panel.

Follow-up: [first-charge attribution and native extent validation](MISTRAL_FIRST_CHARGE.md)
separates file-backed charge variability from recurring anonymous memory
and tests a runtime without PyTorch on one real weight matrix.
