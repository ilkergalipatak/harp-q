# Warm Mistral: which bytes are retained, and when?

This is a resource study of the full incumbent on WSL2/ext4, GPU 0
(RTX 4090, driver 610.88), batch one, FP32/TF32 off, the same 16+8
teacher-forced warm history, cgroup high/max 1472/1536 MiB, no swap,
2560 MiB sampled board. No new input, checkpoint or qualifying clock.
It follows the [rejected row-48 qualification](MISTRAL_COLD_CONFIRMATION.md).

## Memory witnesses, not performance clocks

Start on the same original nine independently sealed score/KV steps.
At each layer boundary count the actual distinct immutable host objects
and separately the GPU cache. For each full inner CPU page of the owned
objects, query residency while the objects are still alive; omit both
shared boundary pages. Linux cgroup charges, process anonymous RSS,
glibc allocation statistics and cumulative bytes returned by readers are
different quantities and cannot be summed. After the final oracle only:
request a glibc trim with the live cache, drop just the RAM cache, then
trim again. Do not run another model forward after the destructive
*diagnostic-only* release. A second independent warm-only scope brackets
initial operators, using adjacent rather than nested RSS deltas.

The first sampled high events were at the end of layer 0 with **zero
cache bytes**; the first retained host object was observed at layer 16.
Prefill grew anonymous process RSS by 756.70 MiB. The 29 objects held
400,490,496 B and 400,371,712 B of fully owned pages were resident.
The two parent readers cumulatively returned 1,596 MiB of transient
bytearrays in 896 calls, not 1,596 MiB of simultaneously live memory.
Final RSS released: 3.38 MiB by trimming with live objects, 249.38 MiB
by dropping only the cache, 132.59 MiB more by trimming after the drop.
This is no justification for clearing the working cache during inference.
The board reached 2538 MiB. Both scopes completed all nine independent
warm oracles; neither was a timing or resource promotion.

In the second scope, the first-layer interval (from built through block
0 return, cache empty throughout) grew anonymous RSS by 363.93 MiB.
Largest adjacent interval: +121.50 MiB across rotary; +83.43 MiB from
embedding entry to first packed expansion; +43.75 MiB between embedding
return and rotary entry. These are observed *first-use intervals*, not
per-operator live object sizes, or a prediction of what replacing one
operator would save. Offline attribution SHA-256
`aad435b5eb85194f9f7c87ed4cb2b03e73a6a2ed8eeac9f013a01de7333d0f7e`.
The allocator counters are not total process RSS; a successful
[malloc_trim](https://man7.org/linux/man-pages/man3/malloc_trim.3.html)
does not say how much memory was returned. The deltas above use actual
process RSS before and after the intervention.

## Registered prospective resource-only intervention

Try replacing only the fixed default rotary computation for in-range,
contiguous positions with views of a verified precomputed table. The
preparation scope uses the actual Mistral config, lookup indices, not
prompt IDs. Compare every row of the 256-position table bitwise with
vendor calculations at widths 1 and 16. File length 262,144 B. Record
the preprocessing scope separately; the candidate reads and uploads
the table inside its own scope. Unsupported sequences fall back.
No encoded token, training datum, warm-score target or model pack goes
into the table. No unchanged-engine replication claim.

Two pairs of fresh single-GPU scopes, order base/table then table/base.
Require original warm scores and active KV at all nine steps, identical
packed read and H2D counters, report *additional* table and position
traffic, retain the 29 RAM objects and full GPU cache. Both table scopes
must show zero high/max events and lower peak than their paired base
with the same hard and board limits before considering any new panel.
Never interpret normalized warm guest reads as measured decode I/O.
Only this resource question is tested; no p95 veto is revised.

## Rotary decision and second, independent startup hypothesis

Both fresh pairs preserved all scores and KV. Board 2538 MiB throughout.
Additional H2D 262,144 B plus 448 B D2H per treated warm history/process.
Control high events 681/253; treated 549/405. Treated peaks lower by
just 69,632/32,768 B. **Fails resource admission**. No timing, no rotary
table in the default runtime; an expensive first-use interval is not an
independently removable memory cost. Immutable report SHA-256
`637cdb634abf79f01e5f7d97644e018e4cf6f281e39f97289e1b9c6660728537`.

Separate hypothesis, without the rotary substitution: startup common
staging is sized by the packed vocabulary (107,520,000 B) but the largest
streamed common projection is only 48,168,960 B. Once both vocabularies
and norms are on-device and before any inference scratch loan exists,
try retiring the **private anonymous** startup mapping in favor of a
fresh demand-paged mapping of identical logical capacity. No live
exported Python buffer may be closed; no source file content changes.
Synchronize the preceding GPU copies in both arms. Verify residency
before, immediately after and at request end with mincore. Two fresh
reversed control/candidate pairs; preserve digest and byte ledgers and
the full RAM/GPU caches. Require zero high/max and lower peak in both
treated scopes for resource admission. Original rotary in every cell.

**Result:** full inner scratch tail resident in both controls, absent in
both candidates (59,351,040 B) after nine forwards. The replacement had
zero resident pages at handoff and exactly 48,168,960 resident bytes
after actual demand. Scores, active KV and packed bills identical; board
2538 MiB all four. Matched cgroup peaks 1,543,905,280 → 1,491,804,160 B
and 1,496,784,896 → 1,437,736,960 B. High events 148 → 0 and 0 → 0;
no max/OOM. **Passes warm resource admission**, not a latency claim.
Digest `654009427a4eb1ab6598c5b0eb5604ad7247dd8628e9e8dbc637afeef5685283`.

New endpoint pilot: apply this single startup change in all three arms
on frozen rows 48–49. Keep the tight caps, complete score/KV and read
ledger tests. Compare the previously available 12-vector prefix with
the old rejected control. Stop on a failed scope; do not use qualification
clocks. Original confirmation remains rejected regardless of this result.

**Rows 48–49 qualified in all three paths.** Three independent processes,
27 full score/KV states each including the nine warm steps. For the two
new histories that is 18 full-vocabulary comparisons per path; not 18
independent prompts. The raw 3 × 9 × 32,000 FP32 file has the same
SHA-256 in all three; the existing failed control's 12-vector prefix
also matches. Host peaks base/serial/early 1,441,456,128 /
1,441,099,776 / 1,440,972,800 B, board 2,538 MiB, zero high/max
events. Per *measured history* 23,234,347,008 guest bytes, 5,888
direct calls, 26,438,270,976 ledger H2D bytes in each arm. This is
not physical NAND traffic. Pair receipt
`e60b1f21e848787e2d16a44cdcc610a60ce0177931071168ad30356252e488c7`.

The remaining seven pairs (50–63) use the same new candidate and
unchanged admission rules. Sequential, no replacement history or
retry; the first refusal stops the sweep. Pass/fail here never starts
a clock by itself. A full result requires all 24 distinct scopes and
their complete receipts; partial progress is not a 16-input result.

## Reproduce and recover

Under `first-loan.s12imq`, the ownership/rotary/scratch evidence
lives in `endpoint-diag.fAHsZJ/host-ownership.6TFHKY`; the independent
qualification lives in `renewed-qualification.tLDfNJ`. The
[SHA-256 ledger](evidence/mistral-warm-ownership.sha256) is relative
to `first-loan.s12imq`. From the ownership leaf, with its flat Python
helpers, replay `audit_warm_ownership.py`, `audit_warm_rope.py` and
`audit_warm_scratch.py`; compare stdout to `attribution.json`,
`rope-result.json` and `scratch-result.json` respectively. For the last
leaf export the pinned parent environment as in `qualify_renewed_pair.sh`
and compare `qualify_renewed_endpoint.py join 0` to `pair.0.json`.

The one-shot sweep supervisor writes `sweep.pid`, logs to `sweep.log`
and saves its terminal exit code in `sweep.status`. Verify the PID,
command **and** cwd (or status and last scope if terminal); do not launch
another sweep because a connection timed out. Only a successful fresh
`sweep_renewed_endpoints.sh replay` qualifies `all-pairs.json`.

**Transport refusal and amendment.** The detached supervisor exited 1
before row 50, during the existing Windows-side GPU idle check. Its
scope has exactly `scope.json` and `board.csv`, zero high/max, no
model vectors, worker, or handoff. The Windows query exceeded 10 s; the
identical UUID query from a live SSH→WSL invocation returned 0 MiB /
0% utilization. This does not prove why the detached call timed out.
No model-bearing cell was retried. `resume_renewed_transport.sh` verifies
the original failure identities and no-output condition, links only the
immutable successful block 0 and runs the same remaining sequence
attached to the calling transport, in `renewed-ssh.g5bp52`. No host
reset, new shard, relaxed admission, or use of the board monitor as a
substitute for the independent GPU check. Monitor `connected.pid`,
`connected.log`, `connected.status` in that leaf and replay there.

Follow-up: the attached sweep [completed all 16 new inputs](MISTRAL_RENEWED_CLOCK.md)
with 24 independently verified process scopes. See that report for the
separate timing experiment; no qualification clock is reused.
