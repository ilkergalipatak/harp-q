# Early middle-stage authentication in streamed Mistral

Protocol fixed before the first GPU run. Use the unchanged one-group
read pipeline, full hybrid Mistral, WSL physical 4090 GPU 0, same 29
host cache entries, 1,472/1,536 MiB cgroup, no swap and 2,560 MiB board
and allocator gate. No weights, precision changes or quality reserve.
Control B is the previous ahead path; S and E both pay for the same new
proof worker with two-thread native verification. S submits the middle
check at demand, E after verified base ownership, before its consumer.
Neither may publish the middle before join. Trace release, demand,
native check, admission, copy and alternate-slot reuse. Charge all
worker memory to the same scope. Stale or corrupt results must fail.

First use separate guarded S/E witnesses on two rows (18 measured
forwards per arm) and the real direct-read failure fixture. Require exact
physical read identities, actual H2D totals per step, raw scores and KV,
all resource bounds and observed earlier execution before opening clocks.
Measure independent processes in order B/S/E, E/S/B, S/E/B, B/E/S;
rows 40–47, warm row 4, batch one, 16 prefill plus eight decode tokens.
Each comparison must beat its matched control by >5% on median sum of
nine forwards, win ≥6/8 requests and not increase pooled decode p95.
Only if **both** pass, open fresh interleaved native Q4_K_M controls and
fresh E repeats. Otherwise keep B and record the negative result. No
promotion to an independent model or a second language-quality sample.

## Qualification on the RTX 4090

Both guarded processes passed (rows 40–41, one warm row, 18 measured
forwards per arm); peak board 2,552 MiB. The file/offset/byte multiset
and actual CUPTI H2D bytes at each forward matched the sealed read-ahead
witness (52,876,541,952 H2D B/arm). Raw logits and per-step active-KV
identities matched. Each middle proof followed its own verified base,
was joined before owned-byte publication, and completed before slot
reuse. All 7,168 decode groups started before demand in E, zero in S.

| Mean wall ms/decode, two guarded histories | Serial proof worker S | Early proof worker E |
|---|---:|---:|
| Inside the native middle proof | 146.95 | 171.56 |
| Part of that proof executed before middle demand | 0.00 | 100.71 |
| Demand to successful proof join, including dispatch if serial | 182.13 | 87.85 |
| Part of the proof overlapping actual GPU activity | 0.00 | 58.07 |

These intervals overlap; do not sum them or infer a serving speedup.
A separate real O_DIRECT fixture tested healthy data, EOF, an altered
base, an altered middle, a previous/wrong generation and a substituted
buffer in both modes. Only healthy trials published bytes; pending
checks were joined even on abort. Corruption was injected in process
memory, never into model files. No new weights or held-out rows.

## Conditional follow-up: a read-only ownership profile

If E misses either internal gate, profile **B**; if E passes internally
but misses the fresh external gate, profile **E**. Do not profile over
another benchmark. This follow-up does **not** enable more prefetching:
it tests whether an already demanded MLP down-projection could borrow
the existing common-file staging buffer while its own layer streams its
14 coupled groups. In particular, a checked common read returns a
memoryview, not an independently owned tensor. Moving it earlier without
proving exclusive ownership until H2D completion would be incorrect.

Use the sealed common index and actual read addresses on both guarded
arms. Reject an intervening common-file read, a different-layer match,
a missing coupled group, a duplicate down read, or any newly introduced
miss. Do not target prefill. In one additional two-row witness of the
qualified control, observe the actual common read, SHA call and upload;
check the complete read address ledger, H2D per forward and state again.
For every proposed decoder miss, require the correct H2D byte count to
start **and finish** within its owned upload interval, no ambiguous DMA
crossing, and the preceding shared-buffer owner to be finished before
the proposed release. Reject a timing diagnostic perturbed by >10%
against this control's two uninstrumented rows. A positive ownership
screen is permission for a later A/B, **not** a predicted performance
improvement or permission to prefetch absent residuals/experts.

## Replay

Keep the [parent lookahead fixture and environment](MISTRAL_GROUP_LOOKAHEAD.md#execution-and-replay).
Create a fresh private `MP` child under `LA`, prepend its absolute path
to the parent's import path, and work from `MP`. Stage the middle ticket,
runner, launcher, fault and audit sources there. Use the same immutable
indexes, native crypto libraries, GPU UUID and model. Run:

```sh
bash launch_middle_proof.sh witness
(set -C; "$py" audit_middle_proof.py witness > witness.json)
(set -C; "$py" fault_middle_proof.py > faults.json)
bash launch_middle_proof.sh clock
```

Only for two passing comparisons stage the current
`external_group_lookahead.py` in MP and run its `middle-launch` mode.
Do not overwrite the older parent script. If the internal or external
gate fails, stage `down_window.py` and the down-screen/observer/auditor/
launcher, run `screen_down_window.py` to a new `screen.json` and then
`bash launch_down_demand.sh`. All profiled and unprofiled processes are
separate, exclusive directories. Replaying `witness`, `clock`, faults
and the applicable external/profile auditor should reproduce their own
JSON byte-for-byte. Keep full scores, indexes and traces on the host.

## Internal clocks: earlier verification does not clear the latency gate

All 12 fresh processes qualified. RTX 4090 GPU 0, driver 610.88,
Threadripper PRO 9955WX, WSL2 6.6.87.2/ext4, Torch 2.7.1+cu126,
FP32/TF32 off. Same hybrid Mistral high endpoint, batch one and
one warm history per process. Each arm matched all 72 measured full
scores and active-KV signatures. Every request read 23,234,347,008 B
via 5,888 guest direct reads. Maximum allocator reservation was
2,153,775,104 B throughout, with no cgroup high/max events.

| Arm | Median nine-forward sum (s) | Median decode (ms) | Pooled decode p95 (ms) | Mean decode (ms) | Peak host (B) | Sampled board (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| B: existing one-group read ahead | 13.451 | 1,426.27 | 1,481.77 | 1,368.04 | 1,499,168,768 | 2,538 |
| S: extra proof worker, at demand | 13.832 | 1,428.11 | 1,736.61 | 1,407.68 | 1,499,729,920 | 2,538 |
| E: same worker, after verified base | 13.193 | 1,401.01 | 1,455.68 | 1,341.72 | 1,501,908,992 | 2,538 |

E won 8/8 vs B and 8/8 vs S. Request medians fell **1.91%** and
**4.62%**, and p95 fell **1.76%** and **16.18%**, respectively. Neither
request comparison passed the preregistered >5% gate. The reduction in
join wait seen under profiling was not a comparable reduction in whole
request latency. Do not promote E, add its worker to the default path,
rerun native Q4 for this rejected candidate, or use these repeated
histories as new quality evidence. Keep B as the HARP comparator.

## Down-projection ownership screen: qualifies for an A/B, not yet a win

Both first-stage witnesses identify the **same nine** actual decoder
misses: MLP down projections of zero-based layers 23–31. Three are
33,030,144 B and six are 48,168,960 B: **388,104,192 B** (370.125 MiB)
of the 597,491,712 common-file B per decode. Other down projections
were resident; fetching them would add work. Each eligible read followed
all 14 coupled groups of its own layer, with no intervening common-file
read between the first group and its down read. Prefill reads all 32
down projections and remains out of scope for this candidate.

One fresh **B** physical witness verified the source memoryview aliases
the existing common scratch. In 144/144 eligible decode uploads the
observed H2D activities fit fully between the authenticated-read return
and upload return, with the exact expected bytes. The previous common
owner had finished before the proposed in-layer trigger. All complete
read identities, scores/KV, per-step H2D and resource checks passed
(sampled board 2,552 MiB). Pooled decode median observer perturbation
was +4.16% versus the two matching uninstrumented B rows, within 10%.

| Observed on 16 decodes, nine misses per decode | Mean ms/decode |
|---|---:|
| Common read + authentication (whole call) | 215.19 |
| Direct read syscall within the call | 65.32 |
| SHA constructor processing the payload within the call | 149.55 |
| Whole call with no observed device activity | 205.55 |
| In-layer window: first group read complete → last middle proof ends | 230.24 |
| Sum of per-extent minima of window and measured service | 196.66 |

Rows are not additive. The last row describes an existing trace, **not**
recoverable latency; overlapping two reads can slow both. Next test one
leased common buffer in these nine layers **only on decode**. Trigger
after the first mandatory group's verified base, not across layer/token
boundaries. Include an incumbent and same-worker serial control. Join
the exact (forward, layer, tensor, offset, length, seal, generation)
before upload and hold the loan until the blocking H2D has completed.
Reject any intervening common read, stale view, short read or bad
digest; drain on abort. No extra whole-projection scratch, cache entry,
H2D or guest read may be silently introduced. Requalify the physical
trace, memory caps and state before any clocks or external claims.

All five reports (middle witness, faults, clocks, address screen and
common profile) replayed byte-identically. The generalized external
auditor also regenerated the preceding native comparison unchanged;
no new native run was opened. [Evidence identities](evidence/mistral-middle-proof.sha256).
Private WSL leaf: `ahead.u0KgR7/midproof.3av18f`. Raw artifacts remain
there. Physical GPU 0 was idle at the final check.
