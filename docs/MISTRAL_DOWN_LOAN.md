# Same-layer common scratch loan: Mistral-7B

Registered before GPU execution. Starting point: the [144 exact DMA windows](MISTRAL_MIDDLE_PROOF.md#down-projection-ownership-screen-qualifies-for-an-ab-not-yet-a-win).
Use only physical WSL 4090 GPU 0, the original hybrid high endpoint,
retained KV, 1,472/1,536 MiB host high/max, no swap and 2,560 MiB
board/allocator bound. Keep coupled-group read-ahead. Prefill and all
resident projections are unchanged. On decode only, select down_proj of
layers 23–31. After the first verified base in the same layer reserve
the original common scratch for that layer's known miss. B = existing
foreground path; S = same loan worker at demand; E = early read and SHA.
Borrow the checked memoryview, never a second whole extent or cache.
Hold through blocking H2D; reject intervening reads, stale generation,
short/damaged/substituted views. Drain outstanding work on abort.

Require an actual fault fixture and two separate S/E instrumented
processes first: same full scores/KV, direct fd/offset/size multiset,
per-forward physical H2D, nine exact target transfers per decode, none
in prefill. Prove dependency, scratch identity, source read and SHA,
early dispatch, join and full H2D bytes before release. Then time
B/S/E, E/S/B, S/E/B, B/E/S, using four pairs of development rows
40–47, warm row 4, one 16-token prefill and eight single-token decodes.
Require >5% lower median sum of nine forwards, ≥6/8 paired wins and
non-worse pooled decode p95 vs **each** control. Conditional on both
passing, repeat E in fresh processes interleaved with eight cold-checked
native Q4_K_M controls and apply the same external gate. No new model
downloads, held-out quality evaluation or cross-family promotion.

First pair rejected before clocks: 0/144 ambiguous serial windows, but
7/144 early H2D end timestamps lay after the framework-return marker
despite exact source bytes. Exact logits do not certify DMA lifetime.
This does not distinguish physical lateness from host/device timestamp
mapping error. Preserve this pair. For a fresh S/E pair, record a CUDA
event on the upload's current stream, synchronize and require positive
completion **before releasing** the scratch, in both uninstrumented and
instrumented paths. Report framework return separately. No clock
tolerance or sleep added; require every entire CUPTI transfer in its
join-to-confirmed-completion interval before opening clocks.

Secondary, descriptive (not a selection gate): report the prefill and
each of eight decode positions separately using the same paired
requests. Do not pool the internal and conditional external panels.
If the external gate fails, test whether extending the **same nine
nonresident targets** to prefill could plausibly explain the remaining
request gap. Use the archived physical incumbent prefill trace to
check actual demand and transfer ownership. Compare the per-extent
minimum of measured service and the in-layer window with the observed
gap; this is a fixed-trace diagnostic, not a speed estimate. Do not
promote a decode-only or phase-specific win in place of the primary.

## Hardware qualification

The [rejected pair](evidence/mistral-down-loan-first.sha256) was not
timed. Its 7 late end stamps were all in the early arm, each a single
transfer of exactly the expected 33,030,144 or 48,168,960 bytes. The
framework return was therefore not an adequate ownership certificate.
No model-output mismatch was necessary to reject it.

With the explicit stream event in **both** worker arms, 144/144 target
transfers in **each** new witness fit strictly between the matching
join and confirmed completion. No prefill loan; 9 per decode on two
histories. The per-forward actual H2D ledger and the complete original
file/offset/byte multiset matched the incumbent: 52,876,541,952 H2D B
per arm across 18 measured forwards. Scores and active KV matched.
No second whole extent or retained cache entry; the authenticated
memoryview aliases the existing direct-read scratch.

| Guarded means over 16 decode steps, ms | S: at demand | E: in layer |
|---|---:|---:|
| Actual checked-read call | 211.20 | 214.59 |
| Direct preadv inside it | 61.77 | 63.81 |
| SHA processing inside it | 149.12 | 150.56 |
| Checked-read time before demand | 0.00 | 213.54 |
| Demand to successful join | 212.48 | 1.18 |
| Checked read concurrent with measured device activity | 8.05 | 41.65 |

In E all 144 reads started early; 114 finished before demand. Most of
the hidden time is **not** concurrent GPU compute: the layer also has
other host-side work. These rows intersect and cannot be added. Real
O_DIRECT and SHA fault trials on layer 23 covered EOF, bad digest,
wrong generation, an intervening read, a substituted buffer and wrong
release, in both scheduling modes. Only healthy reads were admitted.

## Reproduction on the qualified WSL host

Use the [parent physical fixture](MISTRAL_MIDDLE_PROOF.md#replay),
including its completed `down-profile.json`, private model, environment
and GPU 0 UUID. Create a **new empty private directory** for `DL`, export
it and prepend it to the existing Python import path. Stage
`src/harpq/{down_loan,forward_phases}.py` as individual modules and the
runner, launcher, fault test, auditor, external comparator and phase
analyzer from `scripts/`. Work from `DL`; keep all parent artifacts
read-only. These are research fixtures, not stand-alone model downloads.

```sh
bash launch_down_loan.sh witness
(set -C; "$py" audit_down_loan.py witness > witness.json)
(set -C; "$py" fault_down_loan.py > faults.json)
bash launch_down_loan.sh clock
# Only when both comparisons in report.json pass:
# "$py" -u external_group_lookahead.py loan-launch
(set -C; "$py" analyze_loan_phases.py > phases.json)
```

Use the same frozen development inputs, GPU admission and cgroup limits
for all clocks. Re-run the auditors (not the launchers) to compare against
sealed reports. The fault replay reads a model extent but executes no
GPU inference. The original rejected witness is in
`midproof.3av18f/downloan.QlAduh`; its separately fenced successor is
the child `fenced.JHtHnD`. Never pool their observations.

Interpretation: “request” here is the **sum of nine timed forwards**,
not wall time from process launch to text. Prefill is the request sum
minus its own eight aligned decode clocks, not end-to-end TTFT. Phase
attribution uses *paired arithmetic means*, which add; the predeclared
primary is a ratio of request **medians**, which do not. I/O is bytes
reported in the guest, not physical NAND traffic. Common projections
include native-derived Q4_K/Q6_K/F32 in this hybrid endpoint; a timing
difference does not imply a change in quantization quality.

## Internal result: early down reads pass both controls

All 12 fresh, uninstrumented processes passed admission. Batch one;
physical RTX 4090, driver 610.88, Threadripper PRO 9955WX, WSL2
6.6.87.2/ext4, PyTorch 2.7.1+cu126, FP32 with TF32 off. Each arm
matched its reference full scores and active KV across 72 measured
forwards. Each request used 5,888 direct reads / 23,234,347,008 guest
bytes. Peak allocator reservation was 2,153,775,104 B in every scope;
no cgroup high/max events, no swap. Peak board is sampled every 100 ms.

| Arm | Median nine-forward sum (s) | Median decode (ms) | Decode p95 (ms) | Peak charged host (B) | Peak board (MiB) |
|---|---:|---:|---:|---:|---:|
| B: previous one-group lookahead | 13.418 | 1,417.93 | 1,498.05 | 1,500,229,632 | 2,538 |
| S: down worker at demand | 13.451 | 1,422.84 | 1,486.13 | 1,500,508,160 | 2,538 |
| E: down worker in the same layer | **12.171** | **1,272.53** | **1,328.47** | 1,500,655,616 | 2,538 |

E won **8/8** paired requests and **64/64** aligned decode positions
against each control (positions within a history are not independent
requests). Against B: **−9.30%** request median, **−11.32%** p95;
against S: **−9.52%**, **−10.61%**. This qualifies E as the new
internal comparison path at this envelope. It does not establish a
win over llama.cpp, a model-quality change or a runtime-wide default.
As a perturbation check, pooled median decode in each guarded witness
versus its own uninstrumented rows 40–41 differed by −1.36% (S) and
+1.79% (E). Profile intervals explain *where* work moved; the
uninstrumented clocks above measure the actual gain.

Additional descriptive question, recorded after the internal result
and before the external panel closed: does the gap differ when HARP
actually reads terminal residual packets versus when it serves them
from its existing GPU cache? Use the fenced E witness's actual file
identities and the uninstrumented E worker's coupled count and gate
bytes/calls at each position. Pair each position with its B or native
clock. Native is labelled only by the *matched HARP position*, not
assumed to use HARP's cache policy. Report the signed mean delta
contributed per request by each class; their sum must equal the phase
audit's mean eight-decode delta. This stratification does not isolate
the effect of a single packet or introduce another promotion rule.

## Fresh external result: native still wins the request

Four fresh HARP scopes (two requests each) were interleaved with eight
fresh cold-checked llama.cpp b6000 Q4_K_M scopes (one request each;
8 CPU threads, 14/33 layers offloaded). The eight native 64-position
score files matched their own sealed references; HARP again matched
its own full scores/KV. Only the aligned 16-token prefill plus eight
teacher-forced decodes enter the clocks. No internal clocks were reused.

| Engine | Median nine-forward sum (s) | Median decode (ms) | Decode p95 (ms) | Mean guest B/request | Peak charged host (B) | Peak board (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| HARP, early down loan | 12.240 | 1,271.51 | 1,327.23 | 23,234,347,008 | 1,500,426,240 | 2,538 |
| llama.cpp Q4_K_M | **11.792** | **1,158.70** | **1,209.64** | **21,990,874,624** | 1,545,601,024 | **2,370** |

**External fail:** HARP took **3.80% longer**, won **0/8** requests and
had **9.72% higher** pooled p95. Both stayed inside the resource limits,
not at identical realized peaks. HARP includes budget transitions and
argmax in its clock; native stops at its synchronized forward boundary.
The board monitor is outside HARP's cgroup and inside native's. The
fresh HARP median is 0.57% above its separately measured internal E
median. These repeated development histories are not a new quality
sample: the earlier [quality pilot](MISTRAL_FRESH_VERIFIER.md) remains
22.256 HARP vs 21.795 native PPL; equivalence has not been established.

## Where the gap remains

Paired *mean* HARP-minus-native time per request was **+452.46 ms**:
+45.06 ms in prefill and +407.40 ms over the eight decodes. Against
the HARP incumbent the corresponding components were +0.63 and
−1,289.71 ms. The internal gain really was in decode.

| HARP state at matched decode position | Steps per request | Paired positions HARP won vs native | HARP / native median (ms) | Mean HARP − native (ms/step) | Contribution (ms/request) |
|---|---|---:|---:|---:|---:|
| Read terminal residual (210 MiB per position) | 1, 2, 3, 7, 8 | **0/40** | 1,283.14 / 1,155.77 | +127.90 | +639.48 |
| Terminal already on GPU; zero terminal-file bytes | 4, 5, 6 | **24/24** | 1,084.49 / 1,159.45 | −77.36 | −232.08 |

The early loan beat the HARP incumbent in *both* strata: 40/40 and
24/24, respectively. The external split is descriptive, not the effect
of disk time alone. The HARP cache is filled on step 3 and released on
step 7; position, authentication, copies, transitions and GPU work can
all covary. Native is not executing HARP's terminal cache policy.

On both archived prefill witnesses all 9 target H2D intervals had
exact size and ownership. Checked service was 215.53 / 214.98 ms;
the sum of per-extent fixed-window overlap ceilings was just
197.83 / 198.44 ms. On this trace even ideal overlap for *these nine*
in prefill is smaller than the fresh **447.72 ms** difference of request
medians (and the **1,037.34 ms** to reach the −5% boundary). This is
not a hardware lower bound or a predicted speedup. Do not pursue a
prefill-only extension as the explanation for this gap.

**Decision:** keep the event-fenced E path for future HARP comparisons
at this budget; do not claim native parity or advance to Marian/Granite
confirmation. Next profile E's actual terminal misses, separating ordinary
streaming (1, 2, 8), first-use cache fill (3), and release + streaming (7)
from hits (4–6). Time direct read, parent/terminal verification,
host materialization, H2D and device use without double counting.
Bind every extent to its row, file offset, stage dependency and actual
cache state. Reconcile amounts to the 210 MiB per miss step, preserve
the original score/KV, memory, and I/O checks, and compare profiler
perturbation with the existing E clocks. Only then select an optimization;
do not load a future residual just because one of these positions was slow.

Replay `analyze_loan_tail_states.py` after the phase analyzer. For retained
artifacts use [the fenced SHA-256 ledger](evidence/mistral-down-loan.sha256);
the raw token scores, model, receipts and traces stay on the WSL host.
The witness, fault, internal clock, external clock, phase and terminal-state
reports replayed byte-for-byte, as did the earlier one-group native report.
The final GPU 0 sample was 0 MiB / 0% utilization. Six focused portable
tests passed in the WSL interpreter. On Mac, `make check demo` completed
with the project-local CMake and explicit CUDA OFF: 1,894 Python tests
discovered, 38 skipped; 15/35 CTest entries executed and 20 explicitly
skipped. None of those Mac results are NVIDIA timing evidence.
