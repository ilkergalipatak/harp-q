# One-group direct-read lookahead in the full Mistral graph

Registered before running any lookahead GPU cell. The [RAM placement
study](MISTRAL_RAM_EXCHANGE.md) leaves all 29 common host extents intact.
Only the time of the next **mandatory coupled** read may change. No next
token, layer, terminal, KV or unselected expert prefetch; no downloads.

* Use the original physical GPU 0 fixture, full hybrid Mistral, 16+8
  teacher-forced histories 40–47, warm row 4 per cell, batch one. Same
  deterministic weights, two-thread crypto, cgroup 1,472/1,536 MiB,
  no swap, allocator and 100-ms sampled board bound 2,560 MiB.
* Two alternating 3,735,552 B page-aligned base+middle slots, populated
  on first touch before inference in both staged arms. One I/O worker
  in both. Serial submits and waits at demand. Ahead submits at most
  one subsequent group, inside the same 14-group layer. A short or
  failed read must abort; use only after exact extent completion and
  existing CRC/SHA/parent checks. Never carry work over a layer,
  budget switch or request boundary. Do not persist new cache entries.
* Before clocks, require separate guarded physical witnesses for both
  staged arms on rows 40–41: all effective fd/offset/length multisets
  equal the sealed incumbent; actual H2D equal at each of 18 forwards;
  full score and KV identities, IO, caps and worker drain checks pass.
  Observe actual direct-read intervals against device activities and
  foreground verification separately; do not count CPU futures as GPU
  overlap. Guarded timings are diagnostic, not serving measurements.
* Then compare uninstrumented incumbent (I), staged serial (S), ahead
  (A) in four independent three-process blocks: I/S/A, A/S/I, S/A/I,
  I/A/S. No concurrent benchmarks. Against **each** of S and I,
  require >5% shorter median sum of nine forwards, ≥6/8 paired wins,
  non-worse pooled decode p95, and all correctness/resource gates.
  Record a serial-staging penalty rather than crediting it to lookahead.
  If both pass, run fresh native Q4_K_M controls on the same eight rows
  with identical caps, 14/33 GPU layers and eight threads. Match native
  scores to the pinned previous native raw files. Apply the same timing
  gate; a historical baseline alone is not an external speed claim.
  No new language-quality or cross-family gate on these calibration rows.

If opened, the external comparison runs **new ahead processes too**.
Interleave N40/N41/A0, A1/N42/N43, N44/N45/A2, A3/N46/N47, with
each native process cold-checking its own private GGUF. Never pool this
replicate with the internal clocks. Align only the native 16-token
prefill and first eight decode calls; label clock-boundary differences.

Secondary diagnostic (not a promotion gate): in the already recorded
two-row witnesses, measure the time in base, middle and terminal packet
proofs when **neither** a coupled read nor a GPU activity is observed.
Use interval unions; do not subtract two overlapping totals or infer a
speedup from this accounting. Common projection checks are not traced
by this witness.

## Execution and replay

Use the sealed [equal-byte RAM experiment](MISTRAL_RAM_EXCHANGE.md) on
WSL2/ext4 and the original physical GPU UUID mask. `FR` is the fresh
eight-history replication; `EX` is its RAM-exchange child and `PRG` is
the guarded address-audit directory under `EX`. Preserve the original
`GQ`, `C`, `P`, `TWIN`, `RC`, `SP`, `I`, `ROOTR`, `EXLIB` and private
interpreter/import tree. Use a new private `LA` directory and put
`LA:PRG` (expanded paths) first on that tree. Stage `group_lookahead.py`
from `src/harpq/`, and the named run, launch, audit, fault, diagnostic
and external scripts from `scripts/` directly there. The run retains
the validated common RAM placement, GPU-resident activations and live
KV; it does not download or materialize a new model.

From `LA`, with all paths exported:

```sh
bash launch_group_lookahead.sh witness
(set -C; "$py" witness_group_failure.py > faults.json)
bash launch_group_lookahead.sh clock
# Only if the registered internal comparisons both pass:
"$py" -u external_group_lookahead.py launch
```

Use new directories for fresh measurements. To **audit** existing runs
without launching the model, check `execution.sha256`, replay
`audit_group_lookahead.py witness` and `audit_group_lookahead.py clock`
against `witness.json` and `report.json` with `cmp`. Likewise replay
`witness_group_failure.py` against `faults.json` (real direct IO, no
model inference) and, if present, `external_group_lookahead.py audit`
against `external/report.json`. Keep full scores, packs, event traces
and scope logs private on the test host.

## Physical qualification (not a latency benchmark)

Both guarded arms passed on WSL2/ext4, RTX 4090 physical GPU 0 (driver
610.88), Threadripper PRO 9955WX, Torch 2.7.1+cu126, FP32/TF32 off.
For each of 18 measured forwards per arm, the source-file/offset/length
multiset matched the sealed incumbent and CUPTI H2D bytes matched the
forward's upload ledger. Total: **52,876,541,952 H2D bytes per arm**;
the two full score files matched byte-for-byte, with per-step KV checks.
The sampled board peaked at 2,552 MiB in both profiled processes.
The staged request issued exactly 448 coupled reads per forward;
lookahead scheduled 416 of them early, always inside the current layer.

| Guarded decode, means over 16 steps (ms) | Serial worker | One group ahead |
|---|---:|---:|
| Time inside coupled direct reads | 337.25 | 369.17 |
| Of that time, overlapping foreground packet checks | 0.00 | 273.08 |
| Of that time, overlapping observed GPU work | 77.71 | 91.90 |

Read service itself did not get faster. The last two rows intersect and
must **not** be added. These are observations at the Linux guest direct
I/O boundary and CUPTI device timeline, not measurements of NAND bytes
or host-wide CPU utilization.

A real three-group fixture also admitted all three healthy groups; on
an EOF in the next read only the first group was admitted. A corrupted
first middle packet in RAM was rejected by the original native proof
before any group was admitted, while the outstanding next read finished
before teardown. Neither fault required modifying a pack file.

## Internal latency result: both controls beaten at the same bytes

All 12 uninstrumented processes qualified. Each used one warm history
and two measured histories (batch 1); the eight measured requests per
arm were paired by input, not process order. The median request column
is the median **sum of nine forward clocks** (16-token prefill and eight
single-token decodes); it excludes model initialization. Decode p95 is
the pooled empirical percentile over 64 steps per arm.

| Same HARP weights, graph and precision | Median request (s) | Median decode (ms) | p95 decode (ms) | Mean decode (ms) | Peak host (B) | Sampled board (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent, foreground direct read | 16.544 | 1,676.52 | 2,093.86 | 1,680.52 | 1,495,412,736 | 2,538 |
| Serial worker + two staging slots | 16.974 | 1,711.72 | 2,141.00 | 1,726.60 | 1,499,230,208 | 2,538 |
| Same worker/slots, one group ahead | **13.403** | **1,427.30** | **1,472.49** | **1,362.80** | 1,499,426,816 | 2,538 |

Ahead vs incumbent: **−18.98%** median request, **8/8** paired wins,
**−29.68%** p95. Ahead vs matched serial: **−21.04%**, **8/8**,
**−31.22%**. Merely staging on a serial worker increased the median
by 2.60% relative to the incumbent. Every arm read **23,234,347,008 B
in 5,888 guest direct reads per request**. Peak allocator reservation
was 2,153,775,104 B throughout; all 12 scopes had zero memory.high/max
events. The second buffer is real and charged (~3.56 MiB); identical
limits do not mean identical measured host peaks. Each arm matched the
sealed HARP scores and active KV at all 72 measured forwards. This is an
execution improvement for the hybrid high endpoint, not a new quantizer
quality result. Both internal gates opened the fresh external replication.

Descriptive split: the eight-history median for prefill alone was
3,072.23 / 3,168.75 / 2,477.26 ms for incumbent / serial / ahead.
The ahead median was also lower than the incumbent at each of the eight
individual decode positions (not eight independent experiments). These
observations were not additional selection criteria.

## Fresh external replication: native Q4 is still faster

All 12 additional scopes qualified: four new HARP processes and eight
new llama.cpp Q4_K_M processes with 14/33 layers offloaded, eight CPU
threads and a cold-checked 4,368,439,488 B GGUF each time. Each of the
eight new native 64-position score files matched its own sealed reference
byte-for-byte. The HARP processes again matched their own full scores/KV;
the two engines do **not** have identical quantized weights. No clocks
from the internal comparison above are reused below.

| Fresh engine | Median nine-forward sum (s) | Median decode (ms) | p95 decode (ms) | Mean guest B/request | Peak host (B) | Sampled board (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| HARP, one group ahead | 13.533 | 1,425.22 | 1,503.31 | 23,234,347,008 | 1,499,193,344 | 2,538 |
| llama.cpp Q4_K_M | **11.816** | **1,159.30** | **1,204.74** | 21,997,467,136 | 1,545,601,024 | 2,370 |

**External fail:** HARP took **14.53% longer** at the median, won **0/8**
paired requests and had **24.78% higher** pooled decode p95. The repeated
HARP median differs from its internal-panel median by 0.97%. At matched
caps the observed peaks were not identical; native used less sampled
board memory but more charged host memory. HARP clocks include budget
transitions and an argmax; native stops at its synchronized forward
boundary. Board monitoring is outside HARP's cgroup and inside native's.
These are not process launch times, free generation or end-to-end TTFT.

The eight histories are the same calibration panel as the [previous
quality pilot](MISTRAL_FRESH_VERIFIER.md). Identical score files preserve
its PPL of 22.256 vs 21.795 (HARP/native); they do not constitute a
second quality sample or demonstrate noninferiority. Retain the internal
systems result. Do not claim a latency or quality win over native Q4,
or open the Marian/Granite confirmation panel on its strength.

## Remaining work in the physical timeline

On the two guarded histories (16 decoded steps), the following intervals
are **not** covered by either measured coupled reads or device work for
the proof rows; the last row instead excludes all observed proofs and
device work. Unlike the first overlap table, these four rows do not
double-count wall time. They do not cover all graph activity.

| Mean uncovered ms/decode | Serial worker | One group ahead |
|---|---:|---:|
| Base packet proofs | 291.40 | 19.36 |
| Middle residual proofs | 149.13 | **142.96** |
| Terminal residual proofs | 41.99 | 41.54 |
| Coupled direct read only | 259.54 | 70.59 |

The pipeline hid most of the formerly exposed **base** checks, not most
of the **middle** checks. These are measured wall intervals, not a claim
that this much time can be eliminated. The unprofiled comparison is the
source of speed claims.

**Post-hoc feasibility screen, not a new benchmark.** The verified base
must precede publication of the middle residual. For each group, take
the observed interval from end of base proof to start of the existing
foreground middle check. Even with instantaneous dispatch and no
contention, coverage in that fixed interval cannot exceed the smaller
of the interval and the measured middle check. Across 7,168 groups,
1,260 checks fit completely. Mean per decode: 146.29 ms of middle
checks, 173.34 ms of release-to-demand intervals, **129.04 ms** sum of
per-group maxima. The last value is *not* a predicted speedup. It is
smaller than the 214.50 ms external **mean decode** gap on the distinct
unprofiled clocks; middle-only overlap is not evidence of closing it.

**Next falsifiable experiment:** submit the current middle proof after
the base proof succeeds, while the normal base consumer runs. Keep the
existing one-group IO lookahead and placement. Bind proof to forward,
row, slot generation and stage; join and validate before any middle
copy, upload, buffer reuse or KV/budget transition. Stop on stale, short
or corrupt packets; no new cache, weights, weaker proof or held-out
rows. Compare against both the present ahead path and a matched serial
proof worker with the same charged host/board limits and verifier team
size. Require real proof/consume timestamps, identical addresses, H2D,
full states and fault handling before timing. Preserve the registered
>5%, ≥6/8 and p95 gates; any eventual external claim requires its own
fresh native control. A negative screen or timing result is publishable
evidence of a limit and is not grounds to relax the gates.

The primary, external, coverage and fault reports and the earlier RAM
exchange audit replayed byte-for-byte. Run `diagnose_group_lookahead.py`
and `screen_middle_window.py` (stage `middle_window.py` in LA as well)
to reproduce the secondary tables. [Compact evidence identities](evidence/mistral-group-lookahead.sha256).
Raw scores, traces and packs remain private; physical GPU 0 was idle at
handoff. Local `make check demo` used the CPU-only native build, not a
substitute for the WSL hardware measurements.
