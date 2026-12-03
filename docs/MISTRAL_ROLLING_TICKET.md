# One same-layer terminal ticket on full Mistral

Registered before the first GPU run. Parent: [physical terminal-chain
profile](MISTRAL_TERMINAL_CHAIN.md). Fixed hypothesis: prepare verified
base and middle of group B while reading and verifying the already
admitted terminal of A. Never anticipate a terminal before its own
parents or cross a layer, request, budget transition or unselected
group. One original terminal scratch; keep at most two sets of packed
device parents. Emit A then B; unchanged first-use fill / GPU hits.
No new weights, quality panel, or changes to default execution.

Use real O_DIRECT, original CRC32C/SHA-256, index/ancestor identity,
GPU transfer-complete fence before source release, exact whole scores
and active KV, guest fd/offset/length multiset and measured H2D per
forward. Check every group's actual H2D / expand order and charge
extra memory in fresh scopes on WSL 4090 GPU 0. Require real fault
fixtures (short/corrupt/stale/substituted/wrong release) and physical
S/E witnesses before timing. B=previous E down-loan control; S=same
two-group ordering and ticket worker started at join; E=worker at
admission. Eligibility and precision identical. Same 16 prefill + eight
teacher-forced decodes, warm row 4, development rows 40–47. Host
high/max 1472/1536 MiB, no swap; sampled board/allocator cap 2560 MiB.
Keep distinct S/E profile vs uninstrumented receipts. If eligible,
time B/S/E, E/S/B, S/E/B, B/E/S across four blocks. Require >5%
median nine-forward reduction, at least 6/8 wins and non-worse
decode p95 against both controls. Only an internally passing result
earns a fresh independent native Q4 replication; do not open another
model family or held-out data on the strength of a profile.

Post-admission amendment, before any timed comparisons: the initial
serial witness and a separately allocated single-mmap lease witness
failed the measured prefill's exact guest-I/O gate. Keep both failures.
Two diagnostic serial runs (default and two glibc arenas) passed that
gate but both incurred substantial memory.high events. Neither is an
admission witness or a timing sample. Try one fresh B/S/E design with
glibc mmap and trim thresholds both fixed at 131072 bytes in every
worker; the hypothesis is less retained transient heap, not cheaper
authentication. Do not subtract unattributed guest bytes, rerun a
failed timing cell to select a pass, or pool clocks across settings.
In the completed default diagnostic, all 2,688 device groups were
identifiable, but 224 terminal transfer end stamps landed after their
CPU release stamp (maximum 8,088 ns). A CUDA event alone is not
sufficient cross-clock evidence. Before opening the amended witnesses,
add a diagnostic-only readback of the first/last 32 actual destination
bytes, matched against the leased source before release; require both
physical D2H events after the terminal H2D and before its expand. No
clock offset is fitted and no witness timing enters the speed panel.

## What was actually verified on GPU 0

Full 32-layer Mistral-7B-v0.1; original hybrid quantized endpoint,
FP32 activations/KV and TF32 off. WSL2 6.6.87.2, ext4, Threadripper
PRO 9955WX, RTX 4090 driver 610.88, PyTorch 2.7.1+cu126. Same
token matrix, batch one, 16-token prefill plus eight teacher-forced
decode forwards. Cache fill at step 3, release at step 7. Active KV
stayed on device. See the [parent study](MISTRAL_DOWN_LOAN.md) for
precise packing, warm-up and cache accounting. No download.

The materialized run and the single-scratch run both stopped after
the first measured prefill. All ten completed score vectors in each
matched the incumbent prefix. In a separate diagnostic of the first
implementation, the only differing measured validation field was
guest read bytes (+368,640); the leased run had +495,616. Neither
was admitted. Two diagnostic replicas of the leased serial path gave
the original **3,965,190,144 B** exactly, with identical scores and
KV throughout. Per-thread prefill direct bytes were 2,071,461,888
(main), 1,673,527,296 (coupled I/O), and 220,200,960 (terminal).
No observed major fault in those particular prefill intervals. Host
high events over the full scope: 1,730 vs 1,688. Limiting glibc
arenas alone did not isolate the cause of the earlier excess. These
are process/guest counters, not bare-metal NAND traffic.

Both amended *independent* physical witnesses passed. Every measured
forward had the same full token scores and GPU KV digest as the
incumbent, the same extents with multiplicities, and the same H2D
total (52,876,541,952 B over 18 forwards per arm). Each arm checked
2,688 actual terminal H2Ds and the following expand, including
172,032 B of diagnostic edge readback. Both stayed at or below
2,552 MiB sampled board and 2,153,775,104 B reserved by PyTorch.
Host high events remained nonzero (762 serial; 667 early), with zero
hard-limit events, zero OOM and no swap. This does not establish
the allocator as a causal fix. Real-files fault audit: two healthy
publications and fourteen correct rejections, no writes to packs.

| Physical witness (not a clock) | Serial ticket | Early ticket |
|---|---:|---:|
| Starts before demand / 2,688 | 0 | 2,496 |
| Fully verified by demand / 2,688 | 0 | 2,450 |
| Overlap with the next parent's checks / 2,496 eligible | 0 | 2,496 |
| Mean joined wait on terminal-reading decodes (ms) | 197.08 | 31.33 |
| Mean terminal read + proof service on those decodes (ms) | 178.27 | 260.48 |

Starting early hid wait, but individual reads/proofs also took longer
under concurrency. The witness median decode was +21.75% (serial) /
+6.88% (early) relative to a *prior*, unprofiled incumbent clock;
this combines observer and candidate effects and cannot price either.
Use only the separate fresh, identically configured, uninstrumented B/S/E panel
for latency conclusions.

## Internal decision: both comparisons pass at matched settings

12 fresh processes, 8 paired development histories per arm (72 measured
forwards and 64 decode positions per arm). Every cell retained the
sealed scores, active KV, 23,234,347,008 guest B and 5,888 reads per
request. Each arm peaked at 2,538 MiB sampled board / 2,153,775,104 B
allocator reservation. No hard-limit events or OOM; memory.high events
were 526 in B0, 370 in S0, 201 in E0, 44 in E1 and zero in the other
eight timed processes. “Request” below excludes setup and tokenization.

| Arm | Median 9-forward sum (s) | Median decode (ms) | Pooled decode p95 (ms) | Peak host (B) |
|---|---:|---:|---:|---:|
| B: previous early down-loan | 14.753 | 1,495.84 | 1,922.67 | 1,544,019,968 |
| S: same terminal ticket at demand | 14.657 | 1,476.28 | 1,884.16 | 1,543,815,168 |
| E: same terminal ticket admitted early | **13.617** | **1,335.21** | **1,722.03** | 1,543,958,528 |

E vs B: **−7.70%** median, **8/8** requests, **−10.44%** p95.
E vs S: **−7.09%**, **8/8**, **−8.60%**. The evidence for scheduling is
within this panel. Do **not** compare E's percentage to the previous
12.171 s historical B and claim a new absolute best: the unchanged
B graph was ~21% slower in this session under the amended allocator.
Different sessions and the allocator are confounded; the shift also
exists in later blocks without high events. No proof of its cause.

Against B, the mean paired change per request was −321.00 ms in
prefill and −875.76 ms across the eight decode positions. At positions
that really read terminals, E won **40/40**, −177.90 ms/step on
average. At GPU-resident positions it won only **13/24**, **+4.59
ms/step** on average. Against S the corresponding numbers were
40/40 (−164.36 ms) and 9/24 (+11.66 ms). This is not less traffic
or better quantization quality: the candidate overlaps existing
required work and shows no consistent advantage on cache hits.

Before the external panel completed, register a small diagnostic for
the historical shift. Only after GPU workers exit, replay *anonymous
RAM copies only* at the observed sizes: 448 base/middle pairs, with or
without 224 terminal copies, glibc default versus the two fixed knobs,
in eight fresh interpreter processes (balanced reversed order, same
single CPU, one warm + four measured repeats). Capture wall clocks and
minor/major faults, require zero guest disk bytes and major faults in
each measured interval. No hashes, model, SSD, GPU, CUDA pinned staging
or memory-pressure simulation. It can demonstrate sensitivity of this
copy pattern; it cannot decompose full-model latency or exonerate the
allocator without a matched real-model intervention.

## Fresh native result and allocator diagnostic

Eight cold-checked llama.cpp b6000 Q4_K_M workers at 14/33 GPU layers
and eight CPU threads, interleaved with four new HARP workers. All
12 scopes stayed within their identical limits. Only the aligned
nine forward clocks count. This is repeated development data, not a
new fidelity sample or a server-throughput comparison.

| Fresh engine | Median 9-forward sum (s) | Median / p95 decode (ms) | Guest B/request (mean) | Peak host (B) | Board (MiB) |
|---|---:|---:|---:|---:|---:|
| HARP early terminal | 13.510 | 1,328.28 / 1,735.21 | 23,234,347,008 | 1,486,090,240 | 2,538 |
| Native Q4_K_M | **11.777** | **1,159.04 / 1,270.88** | 22,011,879,936 | 1,545,601,024 | 2,370 |

**External fail**: HARP +14.71% in median elapsed time, 0/8 wins,
p95 +36.54%. Both engines matched their *own* archived scores; this
does not imply equal outputs across engines. Mean paired disadvantage
was +152.75 ms prefill and +1,427.04 ms summed decode. HARP beat
native at only 1/40 matched terminal-reading and 2/24 resident
decode positions. No external superiority, new quality claim,
Marian/Granite promotion or runtime-default change.

The later single-core anonymous-RAM fixture on this WSL host showed
strong allocator sensitivity. Parent pairs only: **24.84 ms default →
226.47 ms fixed** (0 → 409,472 median minor faults); parents and
terminals: **27.93 → 251.32 ms** (0 → 463,456). No measured guest
reads or major faults. These are medians of the two process medians
per condition, not model times or estimates to subtract from timings.

**Registered follow-up, before running it:** isolate the allocator on
the *unchanged* B full graph only. Same GPU, model, caps, block 0,
warm row 4 and measured rows 40,41; four fresh processes in order
default / fixed / fixed / default. Compare two paired repetitions,
not four independent prompts. Keep exact original score/KV/I/O and
resource gates per cell; accept directional sensitivity only if the
fixed setting is slower on both inputs in *both* orderings. This
is not a new B/E speed or native test. Do not promote E under the
default allocator from this experiment.

**Control outcome:** all four fresh full-model B workers passed.

| Ordered process | History 40 (s) | History 41 (s) |
|---|---:|---:|
| 1. Default | 12.163 | 12.075 |
| 2. Fixed | 14.696 | 14.699 |
| 3. Fixed | 14.615 | 14.737 |
| 4. Default | 12.053 | 12.152 |

Fixed minus default was +2.533 / +2.624 s in the first ordering
and +2.562 / +2.585 s in the reversed ordering. Descriptive median
over the four observations at each setting: **12.113 vs 14.697 s,
+21.33%**. These are *two* distinct histories. All four workers
had identical full scores/KV, exact guest bills and 2,538 MiB board
peak, with zero host high/max events. Under these tested conditions
the allocator settings themselves slowed the unchanged full graph.
This is not proof that parent copies explain the *entire* delta or
that early tickets would be competitive with Q4 under the default.

**Deployment decision:** retain the original default-allocator
down-loan path as the baseline. Retain the early-ticket mechanism
as a qualified experimental arm, not the recommended configuration.
Next establish a default-allocator E path without weakening measured
guest-I/O equality or DMA lifetime evidence: instrument parent-copy
cost and slot reuse, and, if material, remove temporary allocations
using bounded owned staging with a transfer-completion fence before
reuse. Require a new physical witness and matched default B/S/E;
only then reopen Q4. No promotion to new Marian/Granite panels yet.

## Replay

Start from the [previous sealed environment](MISTRAL_TERMINAL_CHAIN.md#replay).
Set `TP` to its accepted profile directory, set `WV` to a new private
directory, prepend both to `PYTHONPATH`, and stage the six files
named by `launch_rolling_ticket.sh`'s execution manifest there.
Keep all original read-only pack/index paths. From `WV`, in order:

```sh
(set -C; "$py" fault_rolling_ticket.py > faults.json)
bash launch_rolling_ticket.sh witness
(set -C; "$py" audit_rolling_ticket.py witness > witness.json)
bash launch_rolling_ticket.sh clock
```

Never reuse a cell. A failed assertion stops progression. For read-only
replay compare stdout from each audit to its original file with
`cmp`; do not re-run inference into existing directories.

After a completed panel, stage `analyze_rolling_phases.py` and
`wave_phases.py` and write `phases.json` once from the former's
stdout. The phase split is descriptive; positions are not independent
requests. Only if *both* registered internal comparisons pass, run
`"$py" -u external_group_lookahead.py wave-launch`. It interleaves
eight fresh native Q4 histories with four fresh HARP processes,
checks each native cold-file state and pins the same process
allocator settings on both sides. Conditional code is not evidence
that the external experiment was run.

Results in this study were replayed byte-for-byte, including the
external panel, its phase split, the rejected admissions, the
allocator graph and the anonymous-copy report. [Main study hashes](evidence/mistral-rolling-ticket.sha256)
are relative to `wave.osRfZh`; [control hashes](evidence/mistral-rolling-allocator.sha256)
are relative to `lease.wmBcwb/trim.BEnGZJ/edge.gvTKf6/allocator-graph`
below it. Use `bash replay_rolling_ticket.sh` from the accepted
environment, then from the diagnostic child run
`"$py" probe_wave_graph_allocator.py audit | cmp result.json -`.
No weights, raw scores or large traces were added to the repository.
Final sample: GPU 0 idle, 0 MiB. Mac `make check demo` with CUDA OFF:
1,906 Python tests discovered, 38 explicit skips; 15 native cases ran,
20 platform cases skipped. Eight targeted tests passed on WSL. No
Mac timings enter these measurements.
