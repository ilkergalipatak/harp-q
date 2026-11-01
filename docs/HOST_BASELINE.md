# Native Ubuntu host baseline

Latest cache host-latency diagnostics and matched weight-cache measurements: 2026-11-01 Europe/Istanbul, on NVIDIA driver
`580.178.04`. V2 chunk-capacity and fixed-pool SSD-to-GPU comparisons are dated 2026-10-30. The earlier October
sweep used `580.173.02` (2026-10-29 UTC); historical measurements remain attributed separately below.
This is a small reproducibility summary; raw passive, active, and microbenchmark outputs remain
ignored artifacts on the measured host.

## Borrowed validation experiment — rejected

Measured source `9d384fd647e0d3c744c8dacf15e27839e965e675`, isolated workspace
`/home/ilkergalipatak/harpq-validation.SzSrdR/measurement`. The candidate removed validation-only
payload/code/FP32-scale materialization in cached RAM-hit/SSD-miss paths; checks, owners, required
copies and kernels stayed. Both compiled variants passed 23/23 explicit CUDA-ON CTests with no
skips; 157 Python tests passed on both hosts. Mac Clang and Linux GCC12 ASan/UBSan checked host
validation. All 65,536 half patterns, allocation assertions and three deliberately broken checks
were covered. This is not a device-memcheck result.

Hardware/settings: native Ubuntu, kernel 6.11.0-28, Ryzen 9 7950X (32 threads), RTX 4090
(24,564 MiB), driver 580.178.04, CUDA 12.0.140, G++ 12.4, Release, SM89; ext4 on
`/dev/nvme0n1p4` (Samsung 980 PRO 2 TB). Diagnostics OFF; CUDA/io_uring explicitly ON. Synthetic
coordinate-v1 A/B matrices `129x7`, `257x4097`, `257x32769`, 128x128 tiles, group size 32,
prefixes 1–4; GEMV batch 1, no token context/model. Seven modes, repeat/alternate/cleared traces,
256 KiB slots, unchanged GPU/RAM budgets 0/1/32 MiB. Each block uses five fresh-process trials
per condition/variant, two warm-ups and three measured calls. Trial order alternates variants and
rotates modes. Construction/SHA, Clear, destruction and process time are separate from Run.

Each of the first and sole confirmation blocks verifies **2520 trials / 12600 calls** against
independent output, traffic, policy and memory expectations, including warm-ups. Source hashes,
binary hashes, plans and fixtures match exactly between blocks. The earlier three-shape smoke
verifies 252 trials / 504 calls; it is not the performance acceptance gate.

Primary endpoint: wide prefix-4 repeated A, RAM32. Times are medians of five trial medians;
the speedup is the median of paired control/candidate ratios (not the ratio of displayed medians).

| Block | Owning Run ms | Borrowed Run ms | Paired speedup | All 5 primary pairs faster | Overall gate |
| --- | ---: | ---: | ---: | --- | --- |
| First | 9.336540 | 8.493588 | 1.100919 | yes | reject |
| Confirmation | 9.346279 | 8.508859 | 1.098417 | yes | reject |

The primary improvement passes, but other conditions exceed the predeclared maximum paired
median candidate/control ratio of 1.05:

| Block / condition | Median ratio | Pair range |
| --- | ---: | --- |
| First: tail/p1/alternate/gpu1 | 1.101981 | 0.963356–1.414801 |
| Confirmation: tail/p1/repeat/gpu1 | 1.068267 | 0.753959–1.228114 |
| Confirmation: wide/p4/repeat/gpu32 | 1.05008266 | 1.019462–1.074770 |

The last value is **above** the limit; rounding to 1.05 must not turn it into a pass. The first
block's failing group does not fail the confirmation median, but that does not excuse the other
failures. No conditions were excluded, thresholds changed or third block run. This is a conservative
engineering rejection, not statistical proof that each observed regression is caused by the codec.

The primary scratch high-water changes from 574,484 bytes to zero; both variants still reserve
33,554,432 ordinary-RAM bytes, 262,144 pinned bytes and 262,144 streaming-device bytes. Each has
18,874,368 occupied RAM-cache bytes in this case; the three measured calls still copy/upload
47,374,560 logical bytes. No whole-process memory saving, allocation-free entire Run, zero-copy
H2D, full-model speedup, quality/Pareto or W4-throughput acceptance follows from this result.

Limitations: clocks were not locked, the GPU also drives the desktop, five pairs are not a
significance test, and before/after process snapshots do not exclude transient background work.
No other CUDA compute process was listed in those snapshots. A read-only archive/transfer of
first-block evidence ran during the early confirmation block (command 5.18 s; observed progress
about 350/2520 afterward). Its effect is not quantified; it is retained as observer I/O, not hidden
or used to drop trials. No further evidence transfers ran during timing. Both blocks remain
available regardless of the final rejection.

Verdict/ledger: remove the candidate from the delivery runtime (`1f4c725`), keep the allocating
path, preserve the comparison tooling and evidence. The codec/cache implementation and native
CMake return byte-for-byte to pre-experiment `070fa08`; provenance and strict owning-scratch tests
remain. Requesting the rejected option now fails CMake explicitly. Candidate source remains
recoverable at `9d384fd` and in `measurement.bundle`; reproducing ON/OFF requires that historical
checkout, not current HEAD. `8597261` subsequently anchors build provenance to the reporting
checkout; both measured CMake files were independently verified against that guard. It changes
only preflight validation, not measured code or thresholds.

Evidence directories: `build/cache-evidence/validation-{smoke,sweep,confirmation}` in the measured
workspace; Mac mirrors are under `build/validation-check/measurement/`. The first and confirmation
blocks each have 2538 verified artifact hashes (smoke 270); all 131 measured source hashes matched
Mac/Linux before the later wrapper-only hardening. Raw artifacts are ignored, not committed.

| Evidence | SHA-256 |
| --- | --- |
| Measured source hash manifest | `d43713977c7e82b9378e1e20c75a2a3e43c2f32f97ad784a3fcc43bd84c58a5b` |
| Owning executable | `c9174162096258262be296dbd7dc03f4e5145823cef4f79f7412fd560009cfe2` |
| Borrowed executable | `b61a5e45b64d1330159143ca64fe31cc34fb1f384f082e32359253d168b9ac99` |
| First summary | `320d2caaa09085997dd7f1c39165bb9cadea111ec832641e64f9265d5e07c4f5` |
| First artifact hash manifest | `c65724652eb883cf380aa0f77a1453bcd09fb6789c1a248d1b3ab529cb636c91` |
| Confirmation summary | `7128112009bd6854e3c9a5d2e3d2bbe7dfe95d36cf9772848074a63dcfe3c582` |
| Confirmation artifact hash manifest | `6851c25f977784680bfc1d3ea44bc57a417736e7a7e07fd29d2ac85355e97c79` |

Post-rollback delivery verification/recovery is recorded in HANDOFF. The congress concept document
is intentionally unchanged; this ledger reports engineering evidence, not claims for that proposal.

The historical August performance measurements were rebuilt from clean source commit
`2a6c481a077fd11e46fc5e68a6da10b78389a9d5`. The newer packet-ring and `pread -> H2D`
correctness evidence was rebuilt separately from clean source commit
`9cc7dc593ab8c650dd7d21a41dd31e4b2492e246`. Both commits are on branch `main`; no old
performance number is relabeled as a result from the newer runtime.

On 2026-10-29, clean commit `44eac3e6e81ac824ca8929ca65dd89d8934d6fee` passed all 74 Python tests,
four CPU/direct-I/O tests with CUDA disabled, and all nine native tests with CUDA and io_uring
explicitly enabled. The target remained ext4 on `/dev/nvme0n1p4`, with RTX 4090, driver 580.173.02,
CUDA 12.0.140, G++ 12.4.0, and liburing 2.5. Exact commands and CTest log hashes are in
`HANDOFF.md`. This correctness run did not repeat the performance measurements below.

## Host

- OS: Ubuntu 24.04.4 LTS, native x86-64
- Kernel: `6.11.0-28-generic`
- CPU: AMD Ryzen 9 7950X, 16 cores / 32 threads
- RAM: 61 GiB visible, 3.3 GiB swap
- GPU: NVIDIA GeForce RTX 4090, 24,564 MiB VRAM, compute capability 8.9
- NVIDIA driver: `580.178.04` after reboot; historical runs below used `580.173.02`
- CUDA toolkit compiler: `nvcc 12.0.140`
- Host compiler candidates: GCC/G++ 13.3 default; GCC/G++ 12.4 installed for CUDA 12.0
- Build tools: CMake 3.28.3, Ninja 1.11.1, Git 2.43.0
- Direct-I/O tool: fio 3.36; liburing 2.5

The GPU also drives the desktop. The first inventory observed roughly 291 MiB of VRAM in use by
Xorg, GNOME, Firefox, and Nautilus. Performance runs must record or eliminate this background load.

## Target storage

The initial scratch path resolves to ext4 on `/dev/nvme0n1p4`, backed by a Samsung SSD 980 PRO
2 TB. The mounted root filesystem exposes 1.5 TB, with approximately 1.3 TB free during the run.
Other installed NVMe devices and unmounted partitions were not modified.

## Cache host-latency diagnostics: paired OFF/ON — 2026-11-01

Clean measured source `1f9ccf139c1bbb0e1bd84305861201399889b6f0`, private collector `ffdeb2f`,
runtime markers/fault proof `259f9fe`. Workspace: `/home/ilkergalipatak/harpq-cache-diag.b0Idpr/repo`.
This is diagnostic instrumentation, not a runtime optimization. Default OFF compiles the hooks out;
the OFF benchmark has no `diagnostics::` symbols. Public session API, kernels, synchronization,
integrity checks, budgets and file format are unchanged. Diagnostic storage accounting is a
conservative 648-byte allowance (collector/binding/root plus 16 scope frames), not process memory.

Same native Ubuntu 24.04.4 / kernel 6.11.0-28, Ryzen 9 7950X, RTX 4090 24564 MiB, driver
580.178.04, CUDA 12.0.140, G++ 12.4 and ext4 Samsung 980 PRO 2 TB on `/dev/nvme0n1p4`.
Both builds: Release, explicit CUDA/io_uring ON, G++ 12 CUDA host compiler, SM89; diagnostic flag
explicitly OFF versus ON. K9's coordinate-v1 A/B weights/inputs, group 32, 128x128 tiles, 256 KiB
cap, batch one, no model/context/KV. Tail/medium/wide shapes, prefixes 1/4, repeat/alternate/cleared,
all seven modes; five fresh-process trials, two warm-ups and three measured calls. OFF/ON order
alternates per trial and mode order rotates. Each call has independent numerical/source/policy/
memory checks; profiled phase counts are also tied to those independently checked packet counts.

Wide `257x32769`, prefix 4, repeated A. Execution ms are medians of five trial medians with full
trial-median ranges. Paired effect is `100 * (median(ON_trial/OFF_trial) - 1)`, not the ratio of
the two displayed medians; negative effects are not an optimization claim.

| Mode | OFF ms [range] | ON ms [range] | Paired effect |
| --- | --- | --- | ---: |
| Serial | 18.626 [18.527–18.810] | 18.785 [18.711–18.919] | +0.66% |
| Zero retention | 18.488 [18.341–18.594] | 18.648 [18.492–18.684] | +0.65% |
| GPU 1 MiB | 18.484 [18.390–18.703] | 18.773 [18.689–18.839] | +1.40% |
| GPU 32 MiB | 1.489 [1.477–1.581] | 1.490 [1.485–1.493] | -0.09% |
| RAM 1 MiB | 18.635 [18.592–18.725] | 18.874 [18.794–18.994] | +1.43% |
| RAM 32 MiB | 9.036 [9.019–9.070] | 9.213 [9.092–9.309] | +2.11% |
| GPU 1 + RAM 32 MiB | 9.113 [9.004–9.198] | 9.325 [9.137–9.856] | +3.56% |

Dominant ON host regions in that same repeat, ms medians:

| Mode | SSD submit/wait | Host validation | Compute/wait/finite |
| --- | ---: | ---: | ---: |
| Serial | 8.345 | 5.576 | 2.258 |
| Zero retention | 8.448 | 5.481 | 2.279 |
| GPU 32 MiB | 0 | 0 | 1.344 |
| RAM 32 MiB | 0 | 6.588 | 2.043 |
| GPU 1 + RAM 32 MiB | 0 | 6.668 | 2.046 |

The RAM32 validation region is approximately 72% of its ON median call, versus 0.253 ms RAM
copy/preparation and 0.158 ms transfer enqueue. This does **not** mean DMA takes 0.158 ms:
enqueue is host-side only; compute/wait/finite also includes outstanding H2D, joins, D2H and finite
checks. SSD submit/wait includes dispatch and CRC, not pure NVMe service. RAM CRC is in host
validation, while SSD CRC is inside submit/wait; the two validation columns cannot isolate CRC
cost by subtraction. Payload copying/codec checks are not further decomposed in this experiment.

Zero-retention source setup is another 1.383 ms; other/unattributed is 0.518 ms (including source
destruction). Serial workspace/finalization are 0.168/0.132 ms versus zero's 0.034/0.013 ms.
GPU32's 1.344 ms compute/wait/finite is approximately 90% of its ON call, not pure kernel time.
Per-phase medians need not sum to the call median; every raw sample sums exactly to its root
interval including other, and is contained in the external timer within 1000 ns quantization.

Pressure remains visible: wide A/B OFF GPU32/RAM32/mixed are 12.172/15.793/15.663 ms;
ON are 12.370/15.790/15.926 ms. Their respective ON validation medians are 3.454/5.962/5.995 ms.
Cleared RAM32 is OFF 18.875 versus ON 19.121 ms, with 8.493 ms submit/wait and 5.520 ms validation.
Traffic/retention behavior agrees with the K9 oracle; no precision reduction or eliminated checks.
Wide repeat construction medians still span approximately 112.5–115.2 ms across OFF/ON modes;
constructor/SHA, CUDA initialization, Clear and destruction remain separate from Run attribution.

Three of 126 shape/prefix/trace/mode groups exceed the predefined 1.05 paired-median warning:
tail/p1/repeat GPU1 **1.302 [0.845–1.437]**, RAM1 **1.314 [0.816–1.387]**, RAM32
**1.397 [1.021–1.484]**. These are labelled intrusive; do not treat their shares as accurate
uninstrumented attribution. Clocks/background activity are uncontrolled, so not all paired change
can be assigned causally to timer instructions. Even non-intrusive groups retain trial variation:
wide mixed repeat paired effects range from -0.66% to +8.15%, despite its +3.56% median.

1260/1260 full trials / 6300 calls pass: 630 trials and 3150 calls per build. Final clean-source
smoke: 84 trials / 168 calls total. Both CUDA builds pass 22/22 CTests, zero skips; CPU-OFF has
10 passes/12 explicit skips; Mac/Linux 152 Python tests plus smoke/golden checks pass. Collector
Mac ASan/UBSan and Linux UBSan pass. Four diagnostic mutants fail and are restored. Active
observations are checked on real optional/fatal paths, not only the synthetic timing cases.
The device memcheck launcher limitation remains open; host diagnostics are not a race detector.

All 126 source hashes match; source-list SHA-256:
`f03e703927f25c19142ced802b093fe2d1c810af7edf2404b4dbc3cbb1c03f01`.
OFF/ON binary hashes:
`becfd86ae6ad22119a1ccbea9386d2a1bfc874fe0ea505b21766b40e3394c377` /
`e13e7e4d39d400fb72676f3875c524ecd5af76e794a6e6f40963f0844477dfe7`.
All 1277 full-sweep artifact hashes validate on Mac, as do 31 transferred log hashes. Raw evidence:
Linux `build/cache-evidence/diag-sweep`; Mac `build/diag-check/linux/cache-evidence/diag-sweep`.
Summary SHA-256: `4a859a7c39ef29dd76c0eee00606006241fd7fba4c519d5e4ef4790a73fa214f`;
artifact-manifest SHA-256: `eea1d5ab6156e67a7596e32d6bd872eff3cb7449f44556d0aebcefa619c639d4`.

GPU snapshots: 226 MiB desktop use, utilization 8→3%, 52→44 C, P2 throughout, SM 2745→2565 MHz,
memory 10251 MHz, PCIe Gen4 x16. No host settings changed. The diagnostic selects a candidate
for later work: CRC/codec-preserving reduction of validation copies/allocations, measured against
the same controls. It does not establish which suboperation accounts for the 6.588 ms or authorize
that optimization. All LLM quality/TTFT, overlap, optimized-W4/fio/H2D acceptance gates stay open.

## K9 matched serial / zero-retention / GPU / RAM cache — 2026-11-01

Measured clean source `25d5f11069087e7fc018f625d3365d8e21b1c298` in
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`. This adds measurement/oracle tooling only;
runtime, kernels, policy and dependencies are unchanged from K8 (`9aadcab` documentation baseline).
All 121 selected build/native/Python/test/lock files match Mac/Linux. Source-list SHA-256:
`92ab55df712d3435645ef35b1848c5e04980286677714f4ea305e1d86d9c0015`.
Benchmark binary SHA-256: `63fa5f3679ba67ba2622ce0aaee8f470d9fef159852a37f4d794fe4f5145be5e`.

Environment: native Ubuntu 24.04.4, kernel 6.11.0-28, Ryzen 9 7950X, RTX 4090 24564 MiB,
driver 580.178.04, CUDA 12.0.140, G++ 12.4, ext4 `/dev/nvme0n1p4` / Samsung 980 PRO 2 TB.
Release, explicit CUDA/io_uring ON, G++ 12 host compiler, architecture 89, CRC auto/SSE4.2.
Synthetic two-matrix A/B containers, group 32, 128x128 tiles, 256 KiB packet cap, prefixes 1–4,
batch one, no model/context/KV. Shapes: `129x7`, `257x4097`, `257x32769`. Deterministic
coordinate-v1 weights/inputs; input factor and bias vary by call but are identical across modes.

Seven modes: old serial per-call resources; persistent zero retention; GPU-only 1/32 MiB;
ordinary-RAM-only 1/32 MiB; GPU 1 MiB + RAM 32 MiB. Five fresh-process trials rotate mode order.
Each trial has two warm-ups and three measured synchronous Run calls. Traces are AAAAA, ABABA,
and AAAAA with Clear before every call. Small-budget cases reuse these same traces. Every output,
including warm-ups, is NumPy-checked at `2e-4 + 2e-4*abs(reference)`; independent per-packet policy
replay checks exact traffic, admissions/evictions, cumulative counters and memory bounds.
Full protocol and reproducible commands: `BENCHMARK_PROTOCOL.md`, K9 section.

Wide `257x32769`, prefix 4 (nominal eight bits): execution medians of five trial medians, ms.
The brackets show the full trial-median range, not a confidence interval. A/B and cleared columns
are medians; their complete ranges and all prefixes are preserved in the raw summary.

| Mode (retention budget) | Repeated A ms [range] | Alternating A/B ms | Cleared every call ms | Repeat construction ms |
| --- | --- | ---: | ---: | ---: |
| Serial | 18.489 [18.407–18.925] | 18.846 | 18.631 | 112.981 |
| Persistent zero | 18.452 [18.298–18.504] | 18.522 | 18.452 | 113.087 |
| GPU 1 MiB | 18.508 [18.402–18.587] | 18.535 | 18.542 | 112.882 |
| GPU 32 MiB | 1.477 [1.427–1.520] | 12.158 | 18.500 | 114.316 |
| RAM 1 MiB | 18.576 [18.547–18.804] | 18.836 | 18.619 | 112.786 |
| RAM 32 MiB | 9.050 [8.997–9.227] | 15.667 | 18.957 | 113.011 |
| GPU 1 + RAM 32 MiB | 9.039 [8.955–9.081] | 15.603 | 18.926 | 112.587 |

For repeated A, paired speedup medians versus persistent zero are 12.511x (GPU 32), 2.038x
(RAM 32), and 2.047x (mixed). Pair each trial before taking the median; these are not ratios of
the displayed aggregate medians. Serial and persistent zero have overlapping ranges here.
The mixed mode has **no GPU hits** on this wide repeat; its RAM-only-like result is not evidence
that combining tiers necessarily improves speed. Neither 1 MiB-only mode gets hits on this case.

Exact traffic over the three measured wide repeat calls (216 packet requests): serial/zero/GPU1/
RAM1 read 47,628,288 physical SSD bytes, 47,374,560 logical bytes and upload 47,374,560 weight
bytes. GPU32 has 216 GPU hits, zero SSD and zero weight-H2D. RAM32/mixed have 216 RAM hits,
zero SSD, but still copy and upload 47,374,560 bytes. All modes commit 47,374,560 bytes with no
discarded work. This is weight traffic, not zero activation/output transfer or zero GPU work.
Repeat occupancy is 72 charged 256 KiB slots = 18 MiB per retaining tier, within its 32 MiB
reservation. Mandatory staging is an additional 262,144 pinned host bytes and 262,144 streaming
GPU bytes; device vectors are 133,644 bytes. Validation scratch, metadata, caller arrays and
allocator/CUDA overhead are additional, not represented as cache payload.

Alternating A/B needs 144 slots = 36 MiB, exceeding a 32 MiB tier. GPU32/RAM32/mixed get only
90 hits of 216 requests and perform 126 SSD reads (28,532,736 physical bytes). GPU32 H2D is
28,387,800 bytes; RAM32/mixed still upload all 47,374,560 bytes. GPU32 and RAM32 paired speedups
versus zero fall to 1.523x and 1.181x. Peak tier occupancy reaches the full 32 MiB reservation.
Cleared cases have no hits and no traffic savings; RAM32/mixed are slower than zero in these
observed trial ranges. Across all shape/prefix/trace combinations, 16 cache-mode groups have
their entire trial-median range above zero's range; this is descriptive, not a significance test.
Clear is separately timed: wide GPU32 repeat-clear median 0.01753 ms, RAM32 0.00056 ms,
mixed 0.00172 ms. Add individual Clear and Run samples for an application that clears each call.

Smaller shapes, prefix 4 repeated A (ms medians; full ranges in raw results):

| Shape | Serial | Persistent zero | GPU 32 MiB | RAM 32 MiB |
| --- | ---: | ---: | ---: | ---: |
| 129x7 | 1.185 | 0.962 | 0.129 | 0.173 |
| 257x4097 | 3.157 | 2.951 | 0.247 | 1.262 |

Construction includes mandatory index/present-pack SHA, metadata and session storage setup;
it is not pure hashing or included in the Run medians. Wide startup scans 31,810,798 bytes for
both matrices even when only A/prefix 1 is requested; its approximately 113 ms cost remains.
Tail/medium startup scan volumes are 137,422 / 4,138,462 bytes. CUDA initialization, destruction
and full subprocess wall time are separately recorded. No extra native reader pre-open occurs.

All 1260 full trials / 6300 calls pass (2520 warm-up, 3780 measured); smoke passes 42 trials /
84 calls. Mac/Linux: 147 Python tests, smoke and golden checks pass; Linux CUDA-ON 20/20 CTests,
zero skips; CPU-OFF eight passes/twelve explained CUDA skips. K9 numerical/accounting validator
mutants fail as required. No K9 sanitizer rerun is claimed; historical host sanitizer coverage
and the unresolved device memcheck launcher limit remain separately documented in HANDOFF.

Evidence: Linux `build/cache-evidence/k9-sweep`, Mac `build/cache-check/k9-linux/k9-sweep`.
All 1276 files covered by `sha256.json` validate after transfer. Summary SHA-256:
`835f78d6e6617bcda1b6b1d6b5f26da49ce94487ac465cb167f4ee3ef6612d5e`;
artifact-manifest SHA-256: `ce2f569d8b43ca75ab2e1aa8b2b271dfc0b0a9166eb2132cdaf9ed2e22236aad`.
Raw requests/results, fixture fingerprints, source hashes, build settings and profiles remain ignored.

GPU before/after: 226 MiB desktop usage, utilization 9→3%, temperature 45→44 C, P8→P2,
SM 210→2565 MHz, memory 405→10251 MHz, PCIe Gen1→Gen4 x16. No clocks/cache/background workloads
were controlled; no driver/package changes occurred. These are synthetic operator warm-state
comparisons, not cold-cache, tail-latency, LLM TTFT/tokens/s, model quality or compute/copy-overlap
evidence. They do not close optimized-W4, fio, H2D or real-model read-amplification gates.

## V2 chunk capacity: serial real-file GEMV — 2026-10-30

Source `f369244` (measurement contract `f6c01ca`), tested as `f834b0f` plus byte-verified overlays in
`/home/ilkergalipatak/harpq-chunk-gpu.RoLPqP/validated-repo`. All 106 build/native/Python/test/lock
files match Mac/Linux; source-manifest SHA-256:
`b3dc24dc000eef87abd423758fbf2992613ef5af1683dd996a5a8e577fdda1dd`.
Benchmark binary SHA-256: `7a29033402b2063834e2d03530cd401533c8bb4e22ac3fa610f8fb3d78f639d4`.

Same host above: Ryzen 9 7950X, RTX 4090, driver 580.178.04, CUDA 12.0.140, G++ 12.4, ext4 Samsung
980 PRO; explicit CUDA/io_uring ON, sm_89, Release `-O3 -DNDEBUG`, SSE4.2 CRC auto. Synthetic weights,
group 32, 128x128 tiles, batch one, no context/KV. Each shape is quantized once, then losslessly
repacked at all caps. Coordinate-based input/weights are deterministic (no random seed).
All prefixes 1–4 are checked against NumPy, without changing `2e-4 + 2e-4*abs(reference)` tolerance.

Five trials per shape/prefix/cap, two warm-up and three measured full API calls per process;
capacity order reverses on odd trials. Values below are medians of trial medians with full
trial-median ranges. Runtime allocation/registration, direct I/O, validation, H2D, compute, finite
checks, output D2H and owned-resource cleanup are inside execution timing. Reader construction
(metadata plus mandatory SHA scans) and CUDA initialization are separately timed. No pure kernel,
pure hash or cold-cache measurement is implied. No runtime/kernel/default-cap change was made.

Wide matrix `257x32769`, prefix 4 (nominal eight bits):

| Packet cap | Execution ms median [range] | Reader open/validate ms [range] | Reads/call | Physical/logical reads |
| --- | --- | --- | ---: | ---: |
| 64 KiB | 34.551 [34.092–36.492] | 61.331 [60.997–61.645] | 264 | 1.06735 |
| 256 KiB | 18.637 [18.389–18.895] | 55.963 [55.914–56.083] | 72 | 1.00536 |
| 1 MiB | 13.816 [13.748–13.983] | 55.802 [55.384–57.998] | 24 | 1.00542 |

For this workload 1 MiB is 2.50x faster than 64 KiB and takes 25.9% less execution time than 256 KiB;
observed ranges do not overlap. This is a capacity/layout comparison, not an optimized algorithm
or model speedup. Whole-call timings do not identify how much improvement comes from fewer reads,
launches, file opens or synchronizations. Startup remains larger than one execution and scans
16,970,148 / 15,906,379 / 15,886,205 index+pack bytes, even for requested prefix 1.
Quantized-weight fingerprint: `eefd13aca3e6c29e961e800df0bb7cc504fbf4bc057aaed7a5a471d2663890f0`.

Each host/device packet owner reserves 65,536 / 262,144 / 1,048,576 bytes. Peak host validation
copies are 135,188 / 574,484 / 2,297,876 bytes; GPU vectors are 133,644 bytes at every cap, host
row scratch 512 bytes. Metadata, caller arrays and CUDA/allocator overhead are additional.
The larger packet trades memory for fewer serial operations; the 256 KiB default remains unchanged.

`257x4097`, prefix 4: 5.793 [5.693–5.924] / 3.125 [3.106–3.131] / 3.091 [3.082–3.139] ms.
Both larger caps produce the same 172,032-byte maximum packet and 12 reads, so their overlapping
ranges do not establish a meaningful 256 KiB-versus-1 MiB difference.
`129x7`, prefix 4: 1.172 / 1.161 / 1.153 ms, all with identical 8,192-byte packets and overlapping
ranges. Its 65,536 physical / 41,120 logical bytes give **1.59377**, failing the project's <=1.2
read-amplification goal at every cap. Increasing the cap cannot fix a single-tile row tail.
These ratios include packet headers and padded-tile payloads, not original unpadded model bytes.

Late optional failure: corrupted indexed CRC on the last stage-1 chunk, requested prefix 4.
All 15 trials correctly return prefix 1. Median execution: 16.707 / 9.532 / 7.089 ms;
physical/committed-logical bytes: 2.13469 / 2.01071 / 2.01083. Rolled-back H2D bytes remain counted
(3,923,220 / 3,937,620 / 3,676,260 per call). Missing/wasted work is not hidden as useful throughput.

195 full trials (585 measured, 390 warm-up calls) and 15 smoke trials pass. All 210 sweep and 33
smoke artifact hashes validate; raw commands, fixture fingerprints, references, output vectors,
counters, source/binary hashes, profiles and GPU snapshots remain under `build/chunk-evidence/cap-*`.
Mac copies: `build/chunk-cap-check/linux/`. Sweep summary SHA-256:
`768bfc2c15420655315da84b2699ec6175e314fe23cb6954afccf3498ecd9cec`.

GPU before/after: 229 MiB desktop use, 41→48 C, SM 210→2565 MHz, memory 405→10251 MHz,
P8→P2, PCIe Gen1→Gen4 x16. Clocks/cache/background work were uncontrolled. Only isolated temporary
synthetic fixtures were created and removed; no host settings, original packs or drivers changed.
Read amplification, production fio/H2D/W4, TTFT and real-model quality gates remain open.

## Fixed destination pool: matched SSD-to-GPU comparison — 2026-10-30

Tested source: `298a1974c235d0167ac7d262a1b9d1f40dc77e73` (pool code `c003163`), built as `7f165ab`
plus its subsequently committed overlay in `/home/ilkergalipatak/harpq-pool.s0G7oL/repo`.
Source-list SHA-256 `4c8a7f0d8e1211822ea043fdb711670e9d4844d17ab6bba7299e8fba3d500ef4` matches
Mac/Linux. Transfer executable SHA-256:
`2ee07f5ea76900dd2d4c87135702647fb11afb3e144a10d3f7141944b0fd669b`.

Same Ryzen 9 7950X / RTX 4090 / native Ubuntu 24.04.4, kernel 6.11.0-28, driver 580.178.04,
CUDA 12.0.140, G++ 12.4, liburing 2.5, fio 3.36, ext4 Samsung 980 PRO target. Release `-O3 -DNDEBUG`,
CUDA/io_uring explicitly ON, architecture 89 and runtime-selected SSE4.2 CRC. No model, batch or
context applies: this is serialized packet service with no compute submitted.

The opt-in `--include-pooled` sweep retains identical direct/fio/H2D denominators and adds the
one-slot `bridge-pool` beside allocating `bridge`. Both reverse order with all methods on odd trials.
Each case uses 16 MiB warm-up, 256 MiB timed volume and five repetitions on the same temporary
256 MiB pack. CRC stays enabled; each native case has pre/post full-payload D2H checks outside
timing and exact read/SQE/CQE accounting. The pool reserves one payload-sized destination and one
consumer stream before timing; its synchronization/release is inside the timed loop. Fresh-path
allocation/free stays inside timing. Driver allocation/context/stream overhead is extra to the
stated 64 KiB/256 KiB/1 MiB destination byte budgets.

| Payload | Allocating bridge GB/s median [range] | Pooled bridge GB/s median [range] | Ratio |
|---|---|---|---|
| 64 KiB | 0.494 [0.489–0.497] | 1.268 [1.260–1.276] | 2.57x |
| 256 KiB | 1.292 [1.287–1.300] | 2.004 [1.993–2.005] | 1.55x |
| 1 MiB | 2.246 [2.222–2.255] | 2.719 [2.694–2.780] | 1.21x |

Every pooled trial exceeds the allocating path's best trial at the same size; retain the opt-in
pool. Host enqueue means (trial medians) fall from 42.592/43.756/44.918 us to 1.528/1.649/2.157 us.
Critical-path p50 medians fall from 92.839/160.569/428.577 us to 39.900/118.529/383.297 us; p95
medians from 150.999/204.219/448.717 us to 101.049/162.129/393.887 us. Critical path ends at H2D
completion; the whole-loop throughput also includes release. These intervals are not additive
bandwidth estimates or evidence of compute overlap.

Denominator GB/s medians (64 KiB / 256 KiB / 1 MiB): native direct 0.699 / 1.870 / 3.104;
fio QD1 1.570 / 2.397 / 3.486; fio QD8 4.474 / 5.592 / 5.592; queued H2D 18.434 / 24.144 / 25.944.
Direct 64 KiB remains strongly order-sensitive: range 0.692–1.471 GB/s. Do not infer a universal
direct-versus-pooled ranking or close the production fio/H2D gates from these short warm trials.
Read amplification is 1 only for the aligned synthetic fixture, not real model packets.

GPU snapshots: 235 MiB desktop usage, 46 C before and 47 C after, PCIe Gen4 x16, SM clock
2745 → 2565 MHz, memory 10501 MHz, P2 → P0. Clocks were not locked and background desktop work
remained active. No settings were changed. All 132 sweep and 20 smoke JSON hashes validate; raw
evidence remains under `benchmarks/results/pool-*`, with ignored Mac copy `build/pool-check/`.

85 Python tests pass on Mac/Linux; all 12 CUDA-ON CTests pass. The CPU-OFF gate has five native
passes and seven explained CUDA skips. UBSan passes with strict compiler warnings. Removing the
consumer wait makes the lifetime test fail; injected cleanup failures abort as required. Existing
native feedback/replay still passes. Physical multi-GPU was not tested; device-mismatch validation
uses injection. The previously recorded CUDA memcheck launcher failure remains unresolved.

This completes the bounded allocation-pool slice, not a packet cache or full inference runtime.
Consumers must use the owned stream; the existing GEMV/model adapters are not yet connected to
pooled stage packets. No model-quality, TTFT, token-latency or production acceptance claim is made.

## Serial destination allocation diagnostic — 2026-10-30

Source: `47c8c556615b58b11d2358beba5a246850ff6e13`, tested as `e7e930f` plus its subsequently
committed source overlay in `/home/ilkergalipatak/harpq-destination.1iPAYo/repo`. Source-list SHA-256:
`81c789eeec7a2fb2f262cb4c4cd828d3cce64f91a6d4256bfa87742502057aee` (Mac/Linux match).
Executable SHA-256: `0066aaf42ef38845e86ad18d3bebfb41c2abd8c3a4ae52ab35d1fe95788c8b3f`.
Same host above, driver 580.178.04, CUDA 12.0.140, G++ 12.4, Release `-O3 -DNDEBUG`, sm_89,
CUDA/io_uring ON, CRC auto/SSE4.2. No filesystem I/O, model, batch or context in this diagnostic.

One registered host slot; serialized enqueue/completion wait; fresh destination per transfer versus
one preallocated destination reused only after completion. Host fill/CRC, registration, reusable
allocation/teardown and two full D2H verification transfers are outside timing. CRC remains enabled.
Each case has 16 MiB warm-up and 256 MiB timed volume, five trials; both size and mode order reverse
on odd repetitions. The values below are medians across trial means, with full observed ranges.

| Payload | Fresh transaction, us [range] | Reused transaction, us [range] | Ratio of medians |
|---|---|---|---|
| 64 KiB | 66.817 [66.799–70.882] | 6.432 [6.422–6.439] | 10.39x |
| 256 KiB | 76.901 [76.669–77.221] | 14.103 [14.080–14.132] | 5.45x |
| 1 MiB | 123.601 [123.236–123.759] | 49.636 [49.582–49.739] | 2.49x |

Fresh allocation/free component medians (us) are 32.768/26.491, 34.639/27.078 and 36.825/34.100.
Enqueue-plus-wait medians fresh → reuse are 7.624 → 6.383, 15.167 → 14.054 and 52.573 → 49.586 us.
Fresh/reuse transaction p50 medians are 65.659/6.399, 75.379/14.060 and 123.088/49.709 us;
p95 medians are 71.589/6.560, 83.209/14.200 and 127.799/50.059 us. Component medians need not sum
exactly; the runner checks containing intervals for each trial. No CUDA-event bandwidth claim.

GPU snapshots before/after: 235 MiB desktop allocation, 40 → 45 C, utilization 8 → 56%, P8 → P2,
SM clock 210 → 2745 MHz, memory clock 405 → 10251 MHz, PCIe Gen4 x16. Clocks were not locked,
background desktop processes were not stopped. Five warm trials are not cold-cache or steady-state
production evidence. Raw summaries/snapshots/hashes remain in `benchmarks/results/destination-*`;
all 15 JSON hashes validated after copying to the Mac's ignored `build/destination-check/`.

83 Python tests pass on both hosts. Linux CPU-OFF: five pass, seven explained CUDA skips;
CUDA-ON: all 12 pass. UBSan, invalid-argument checks and Python/native verification mutants behave
as expected. CUDA memcheck remains unavailable as evidence: initial injection-library lookup failed;
an explicit installed-library path then reached a launcher failure before instrumentation, also
reproduced on the unchanged H2D executable. No package repair or security changes were attempted.

Conclusion at that diagnostic checkpoint: allocation reuse merited a bounded owning lease; the
bridge still allocated per packet. The newer fixed-pool section above records its subsequent
implementation and matched SSD measurements. The standalone diagnostic ratios must not be
extrapolated to SSD-to-GPU or model throughput. All production acceptance gates remain open.
See `BENCHMARK_PROTOCOL.md` for timing scope and `HANDOFF.md` for the current recovery state.

## CRC acceleration comparison — 2026-10-30

Tested source is byte-identical to `6da9b9535b67d07e24447dfaf87da9e2b1fdbe41`. The measurement
workspace recorded `4122ca4` plus the subsequently committed source diff; its preserved source
list SHA-256 is `5fb26590b3ea8d733af3bb45681b2720e37eba9cab162293374f10db24d5abbd`.
Isolated workspace: `/home/ilkergalipatak/harpq-crc-sse.g3QAP5/repo`. The primary Ubuntu checkout
was not changed. Neither pack format, quantizer, CUDA kernels nor transfer benchmark logic changed.

Same Ryzen 9 7950X / RTX 4090 host, Ubuntu 24.04.4 / kernel 6.11.0-28, driver 580.178.04,
CUDA 12.0.140, GCC/G++ 12.4, liburing 2.5 and ext4 Samsung 980 PRO target. Both Release builds
use `-O3 -DNDEBUG`, CUDA/io_uring explicitly ON and architecture 89; the only mode difference is
`HARPQ_FORCE_PORTABLE_CRC32C=ON` (control) versus OFF (runtime-selected SSE4.2). A debugger
breakpoint confirmed entry into `Crc32cSse42`; disassembly contains `crc32q/crc32b` only in the
auto binary. The control CRC and transfer binaries match the earlier portable baseline hashes
exactly. No global ISA flag or integrity-check bypass was used.

Both modes passed their five CPU/direct-I/O tests (six explained CUDA skips only in the CUDA-OFF
build), all 11 CUDA-ON tests with zero skips, GCC ASan+UBSan and the corruption/invalid-argument
smoke. All 78 Python tests passed on Mac and Linux; Mac ARM passed its fallback sanitizer test.
An ignored mutant skipping the final tail byte failed the CRC tests, including irregular chunking.
No real CPU lacking SSE4.2, x86 Clang or MSVC run was performed; fallback was tested on Mac ARM and
with forced-portable GCC builds. No additional platform-support claim is made.

Each variant used the unchanged sweep: 64 KiB, 256 KiB, 1 MiB; five repeats; 16 MiB warm-up and
256 MiB measured per case. Sizes/methods reverse on alternate repetitions. The complete portable
sweep ran **before** the complete auto sweep: variants themselves were not interleaved. Both
used their own fsynced temporary synthetic file on the same filesystem, deleted at completion.
CRC probes used hot CPU buffers, five trials and the same volumes. Final checksums matched
between variants for all 15 CRC trials. No model, batch/context, KV cache or compute was involved.

Decimal **GB/s**, median **[min–max]**; every trial retained:

| Payload | Direct + CRC, portable | Direct + CRC, SSE4.2 | SSD→GPU, portable | SSD→GPU, SSE4.2 |
|---|---|---|---|---|
| 64 KiB | 0.349 [0.345–0.456] | 0.725 [0.720–1.470] | 0.291 [0.291–0.292] | 0.495 [0.490–0.497] |
| 256 KiB | 0.516 [0.511–0.545] | 1.756 [1.735–2.125] | 0.459 [0.445–0.459] | 1.275 [1.271–1.281] |
| 1 MiB | 0.576 [0.451–0.582] | 3.126 [3.099–3.146] | 0.534 [0.403–0.540] | 2.246 [2.230–2.248] |

| Payload | CRC µs/packet, portable median [min–max] | CRC µs/packet, SSE4.2 median [min–max] |
|---|---|---|
| 64 KiB | 94.879 [94.772–106.329] | 4.529 [4.504–4.743] |
| 256 KiB | 380.960 [380.256–381.109] | 18.110 [18.092–18.121] |
| 1 MiB | 1526.353 [1525.246–1529.394] | 72.557 [72.538–72.604] |

Verdict: **retain**. At 1 MiB, isolated CRC is approximately 21.04x faster, direct+CRC throughput
5.43x and SSD→GPU throughput 4.21x higher. At every size, the auto native paths' worst observed
rates exceed the controls' best rates. The gains therefore exceed the observed variance, but the
ratios are scoped to this warm synthetic, QD1 workload—not to model throughput or a production SLA.

Control runs included a storage slowdown in the 1 MiB cases (fio QD1 down to 1.005 GB/s and QD8
to 2.275 GB/s); those trials were not discarded. The 64/256 KiB direct path still varies with
method order. GPU snapshots differed: portable 42–45°C / 810–2565 MHz, auto 46–48°C / 2565–2745 MHz,
225 MiB VRAM occupied in both, 0–16% utilization across snapshots. Clocks were not locked and
sampling was not continuous. Do not assign every observed difference to CRC or infer overlap.

Capability medians (portable → auto), GB/s:

| Payload | fio QD1 | fio QD8 | Isolated queued pinned H2D |
|---|---|---|---|
| 64 KiB | 1.570 → 1.579 | 4.474 → 4.130 | 18.371 → 18.390 |
| 256 KiB | 2.376 → 2.314 | 5.711 → 5.263 | 24.143 → 24.153 |
| 1 MiB | 3.486 → 3.532 | 5.592 → 5.478 | 25.925 → 25.927 |

Auto native-direct/fio-QD1 median ratios are 45.9%, 75.9%, 88.5%. The two larger sizes exceed
the diagnostic 75% line, but 64 KiB does not; no general production gate is closed. Runtime H2D
remains timing/queue-semantics-unmatched to its isolated denominator. Read amplification was 1
only for these aligned fixtures, with exact bytes and SQE/CQE counts. Model quality, optimized W4,
TTFT, token latency and compute overlap remain unmeasured.

At 1 MiB, bridge median-of-trial means changed: read/CRC/dispatch 1832.050 → 338.217 µs,
host-observed H2D 52.949 → 52.705 µs, enqueue 46.467 → 44.763 µs. Critical-path p50 changed
1905.942 → 431.418 µs and p95 1983.061 → 446.009 µs (medians of each trial's statistic, not pooled
percentiles). Enqueue overlaps H2D; these components must not be added or used as exact attribution.
Per-packet destination allocation/free and small-packet queue/order effects remain open targets.

Raw evidence is in that isolated workspace's `build/evidence/` and `benchmarks/results/`:
117 JSON hashes verified per full sweep and 18 per smoke, 270 in total. Ignored local copy:
`build/crc-check/linux-sse-evidence/`. Test commands and log hashes are in `HANDOFF.md`.

| Artifact | SHA-256 |
|---|---|
| `sweep-portable/summary.json` | `3252dd73edeef17f085b59d95c3547e8f9a60398ad55932abf9c91c41523f048` |
| `sweep-auto/summary.json` | `6d742d610ccc7dc41d66d9e98a59b11b7c649807a61e9f64f0d67a1f04cefbc6` |
| `sweep-portable/sha256.json` | `f42a56029f2712d52cf5014de93730042b8709f2bdf0d7d161789f5007847c0d` |
| `sweep-auto/sha256.json` | `42d950eb1d930291aa948e74c1777a7311a323d3315870ab67c76be1b818b058` |
| `build/evidence/crc-portable.json` | `21b03b46d9d9fca9121886100b58596a4329eb554f0f4fe40ee472d231b49148` |
| `build/evidence/crc-auto.json` | `94c6cf2b7bcda34bff1dd2079665de0eeaf5edbae58f6e94dd5fa905b275a76f` |
| `build/evidence/source.patch` | `be184891d3a797253e3f0cea13d31401a82ddd046cfc64bae4ca00a9e66a2f58` |
| auto CRC binary | `38279fdc8731488c8bbc9bb21e92024ae97c792ea7b367635ba4ac3260fb318e` |
| portable CRC binary | `97928c1383ae91f0a935055bba186b57a737c6401cb7072a5000a9bdff0ecc94` |
| auto transfer binary | `fe164ef6cb6e40a29311220f3d6dd65b25014f7fb02843847beb97cd26da7f7b` |
| portable transfer binary | `af7ba6d8ce7a806d4449466ba48512494568aca3895c404edbf1cd2831dbf446` |

## Post-reboot baseline and isolated CRC cost — 2026-10-30

The user reboot resolved the loaded-module/NVML mismatch: both module versions and `nvidia-smi`
now report `580.178.04`. No packages, clock policies or security settings were changed by the
agent. Tests ran in `/home/ilkergalipatak/harpq-crc-verify.fMcI3j`, isolated from the clean primary
Ubuntu checkout. Source was `1013fd26997b9a918f5b5f71fb90e623558f1972` plus the local CRC diagnostic,
its CMake target and expanded stage-codec tests; **no runtime algorithm changed**. This is not
a clean-commit performance claim. The patch, added source file and source hashes are retained
under `build/evidence/`; all recorded source hashes match the Mac working tree.

Toolchain: CMake 3.28.3, GCC/G++ 12.4.0, CUDA 12.0.140, liburing 2.5, Python 3.12.3 / NumPy 2.3.5.
Release used `-O3 -DNDEBUG`, explicit CUDA/io_uring ON and architecture 89. Before enabling CUDA,
the separate CUDA-OFF/io_uring-ON build passed all five CPU/direct-I/O tests and recorded six
explicit CUDA skips. All 78 Python tests, doctor and golden drift passed. The CUDA-ON build then
passed **all 11 native tests with zero skips**, including the new CRC smoke test. Expanded
stage-codec tests also passed GCC ASan+UBSan with strict warnings. The transfer smoke runner
rejected invalid arguments/volume and CRC corruption in both direct/bridge paths.

Same bounded protocol as the earlier sweep: 64 KiB / 256 KiB / 1 MiB, five repeats, 16 MiB warm-up
and 256 MiB timed volume, alternating size/method order, QD1 native paths, QD1/QD8 fio and queued
CUDA-event H2D. Scratch: ext4 `/dev/nvme0n1p4`, `rw,relatime`, Samsung SSD 980 PRO 2 TB. The runner
removed its synthetic fixture; the scratch directory was empty afterward. No model, batch,
context, active KV cache, compute overlap or cold-cache claim is involved.

Decimal **GB/s**, median **[min–max]**, all five trials retained:

| Payload | fio QD1 | fio QD8 | Native direct + CRC | Native SSD→GPU | Isolated pinned H2D |
|---|---|---|---|---|---|
| 64 KiB | 1.570 [0.771–1.588] | 4.474 [4.401–4.550] | 0.350 [0.346–0.457] | 0.292 [0.290–0.294] | 18.394 [18.331–18.449] |
| 256 KiB | 2.376 [2.355–2.397] | 5.592 [5.478–5.711] | 0.518 [0.512–0.544] | 0.459 [0.458–0.460] | 24.142 [24.122–24.187] |
| 1 MiB | 3.486 [3.486–3.486] | 5.592 [5.478–5.592] | 0.583 [0.580–0.583] | 0.541 [0.539–0.544] | 25.924 [25.915–25.960] |

At 64 KiB the native direct path varied with alternating method order; fio's first QD1 trial was
also substantially slower. These are retained, not discarded as outliers. At 1 MiB, fio's five
QD1 read durations all rounded to 77 ms, so the identical displayed rates do not establish zero
variance. Do not attribute differences from the older-driver run to the driver itself: desktop
load, clocks and device state were not controlled.

The standalone CPU CRC diagnostic used the same three sizes, warm-up/timed volumes and five
trials per size, but hot buffers without storage/CUDA/dispatch. Results:

| Payload | CRC GB/s, median [min–max] | CRC µs/packet, median [min–max] | Bridge mean read/CRC/dispatch µs, median of trial means |
|---|---|---|---:|
| 64 KiB | 0.685 [0.670–0.686] | 95.699 [95.481–97.823] | 148.596 |
| 256 KiB | 0.683 [0.683–0.684] | 383.598 [383.212–383.788] | 485.492 |
| 1 MiB | 0.682 [0.682–0.682] | 1537.752 [1537.260–1538.128] | 1812.414 |

Process CPU / wall time was approximately 0.9999 in each size's median trial ratio. **Inference:**
the portable CRC implementation is a substantial CPU cost and now a measured optimization target.
These independent runs do not provide an exact percentage decomposition of the storage path;
do not subtract their times or infer overlap. Keep CRC checks enabled when evaluating acceleration.
`perf_event_paranoid=4` still prevents CPU sampling; no permission setting was changed.

Native-direct/fio-QD1 median ratios are 22.3%, 21.8% and 16.7%, below the diagnostic 75% target.
The H2D measurements still have different queue/timing semantics from the serial runtime, so
the 80% gate remains unevaluated. Synthetic logical/physical read amplification was 1, with
exact SQE/CQE counts, statx memory/offset alignments 4/512 and a 4096-byte ring alignment. No
model-quality, optimized-W4 or production acceptance gate is closed.

GPU snapshots: 225 MiB occupied, 0–4% utilization, 43–45°C, SM 2565–2745 MHz, PCIe generation 2/4
at x16. The GPU drives the desktop; clocks were not locked and snapshots are not a continuous
timeline. Full command records and 117 checksum-verified JSON artifacts are under
`benchmarks/results/reboot-baseline/`; smoke has 18 verified artifacts under `reboot-smoke/`.

| Artifact in isolated clone | SHA-256 |
|---|---|
| `benchmarks/results/reboot-baseline/summary.json` | `6f555c430215f7922b4d99e3c4fdd07c66e9c42abbc046c1d55827741be1d415` |
| `benchmarks/results/reboot-baseline/sha256.json` | `7684082ee9f43dfb6aad35154a574b34b025d3bcfde566d60edd3758591f07ae` |
| `build/evidence/crc32c.json` | `28606877653aa7f3c92fb47fa04bb82c188071db8c4cb096044448e32cb565e9` |
| `build/evidence/tracked-source-sha256.txt` | `043b1c7c1fc5ea35b40838a7072cf7474480cac4533e1ecbb378dcfd86eb0d2d` |
| `build/evidence/source.patch` | `e6374ef0188ba79012c51242fd44e7f07ebcc1b05f32b5069fee25ba5da9df9b` |
| `build/evidence/host.json` | `a60e6610e24e63e590b108d26e53f63a7ecd75cb36c4ecce1621a35d7ff45ce1` |
| `build/cpu/native/harpq_crc32c_benchmark` binary | `97928c1383ae91f0a935055bba186b57a737c6401cb7072a5000a9bdff0ecc94` |
| `build/cuda/native/cuda/harpq_transfer_benchmark` binary | `af7ba6d8ce7a806d4449466ba48512494568aca3895c404edbf1cd2831dbf446` |
| `build/cuda/native/cuda/harpq_h2d_benchmark` binary | `022f9473aa6b506680247d9b01758344ab84bbb6d5403a7a640bbf023a665a1a` |

The source list covers tracked `CMakeLists.txt`, `native`, `src`, `tests`, `scripts`, `Makefile`
and `pyproject.toml`, followed by the new untracked `native/benchmarks/crc32c_benchmark.cpp`.
The captured patch reflects documentation at test start; later results-only documentation edits
do not affect this source digest. A local ignored copy of the records is under
`build/crc-check/linux-reboot-evidence/`. Reproduction commands are in `HANDOFF.md`.

## Earlier SSD/H2D baseline — 2026-10-30, driver 580.173.02

Source: clean `decdf707f4963b0aefae83d9252b304ef8728cc5`, CMake Release (`-O3 -DNDEBUG`), G++ 12.4,
CUDA 12.0.140, architecture 89, CUDA/io_uring explicitly ON. Runtime algorithms are unchanged from
the fifth slice; this commit adds measurement tools. Before measurement, the byte-identical
verification source passed 78 Python tests, all ten native tests, and the new smoke runner's
invalid-size/volume/mode and corrupt-CRC checks. Both Mac and Linux passed the Python suite.

The scratch directory was on ext4 `/dev/nvme0n1p4` (`rw,relatime`), Samsung SSD 980 PRO 2 TB.
The runner created/fsynced one 256 MiB synthetic pattern file and removed it afterward. No
existing pack, raw device, clock policy or user process was modified. No model, model batch,
context or KV cache was involved; the fixture is deterministic (`byte[index] = index % 256`).
Each case uses 16 MiB warm-up and 256 MiB timed volume, five repetitions, and alternating method/
size order. Native direct/bridge use one slot and QD1; fio uses QD1 or QD8; isolated H2D queues
copies on one stream with CUDA-event timing. See `BENCHMARK_PROTOCOL.md` for endpoint differences.

All rates are decimal **GB/s**, median **[min–max]** of five trials:

| Payload | fio QD1 | fio QD8 | Native direct + CRC, QD1 | Native SSD→GPU, QD1 | Isolated pinned H2D |
|---|---|---|---|---|---|
| 64 KiB | 2.049 [1.688–2.065] | 4.067 [3.948–4.474] | 0.503 [0.353–0.515] | 0.306 [0.304–0.307] | 18.469 [18.326–18.490] |
| 256 KiB | 2.632 [2.632–2.658] | 5.478 [5.369–5.711] | 0.524 [0.519–0.562] | 0.470 [0.469–0.471] | 24.134 [24.104–24.181] |
| 1 MiB | 3.532 [3.532–3.532] | 5.478 [5.478–5.592] | 0.582 [0.581–0.583] | 0.542 [0.539–0.544] | 25.925 [25.919–25.989] |

fio reports elapsed read time at millisecond resolution; the five 1 MiB/QD1 trials all rounded to
76 ms. Identical displayed rates are not proof of zero variance. Larger repetitions/volumes and
controlled background load are required for fine-grained performance claims. The 64 KiB native
direct case varied substantially; keep its full range instead of discarding the slow first run.

Bridge latency audit, median of each trial's statistic (microseconds):

| Payload | Critical p50 | Critical p95 | Mean read/CRC/dispatch | Mean host-observed H2D | Mean enqueue call |
|---|---:|---:|---:|---:|---:|
| 64 KiB | 183.837 | 197.526 | 138.438 | 8.722 | 42.367 |
| 256 KiB | 525.290 | 546.550 | 471.779 | 16.157 | 44.120 |
| 1 MiB | 1898.377 | 1916.536 | 1805.812 | 52.531 | 45.857 |

The enqueue call includes allocation and asynchronous submission; it overlaps the H2D observation
interval. Do not add these columns or interpret them as CUDA-event bandwidth. Whole-loop
throughput includes free/cleanup; per-packet critical-path latency ends before that cleanup.

Inference: the current read/CRC/dispatch stage is the leading optimization target, not proof that
PCIe is saturated. The portable byte-at-a-time CRC implementation is a candidate that must be
profiled separately before attributing the entire gap to it. Native-direct/fio-QD1 median ratios
are about 24.5%, 19.9% and 16.5%: well below the 75% target in this diagnostic workload. No
throughput acceptance gate is closed. Queued H2D is not a valid 80% denominator for the differently
timed serial runtime component. All synthetic reads had logical=physical bytes, one SQE/CQE and
read amplification 1; this does not establish amplification for real model packet layouts.
STATX_DIOALIGN reported memory alignment 4 and offset alignment 512; ring alignment was 4096.

GPU snapshots: about 637 MiB occupied by the desktop, 0–7% utilization at snapshot times, 40–45°C,
SM clocks 210–2565 MHz, PCIe generation 1/2/4 at x16. Clocks were not locked; snapshot values are
not a continuous timeline. No overlap, compute kernel, cold-cache or model-throughput claim is made.

Reproduce from the repository root:

```sh
cmake -S . -B build/benchmark-decdf70 -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/benchmark-decdf70 --target harpq_transfer_benchmark harpq_h2d_benchmark --parallel 4
PYTHONPATH=src .venv/bin/python -m harpq profile-host --output artifacts/host-transfer-decdf70.json
.venv/bin/python scripts/benchmark_transfers.py --build build/benchmark-decdf70 \
  --scratch "$PWD/build/benchmark-decdf70" --output benchmarks/results/transfer-decdf70-20261030
```

Choose a new output directory for reruns; the tool refuses to overwrite it. Raw records remain on
Ubuntu in that ignored result directory: 117 JSON artifacts were checksum-verified. `sha256.json`
lists each command/stdout/stderr record, binary hash record, snapshot and summary. Main digests:

| Artifact | SHA-256 |
|---|---|
| `summary.json` | `1c4323062b4fdcd524be3712e915b170fb64c023817a6a7d19d9652b34442e8c` |
| `sha256.json` | `ff808c0c178fb305aa72f1b5d9223da1cc1b898905885defdb4381aa1c18fdcf` |
| `artifacts/host-transfer-decdf70.json` | `4bff2b2c964dc99aebdfaf36a36d939eb9a7e4400ceb5021165ce3193fd3bba4` |
| `harpq_transfer_benchmark` binary | `af7ba6d8ce7a806d4449466ba48512494568aca3895c404edbf1cd2831dbf446` |
| `harpq_h2d_benchmark` binary | `f2450018d5d2fdc61095a431820d74c6b186075bb07efa6ee5a5af6d5f645b8c` |

## Verified reference gates — 2026-08-09

- The runtime repository for that run was clean at commit
  `9cc7dc593ab8c650dd7d21a41dd31e4b2492e246`.
- All 67 Python CPU/reference tests passed on Python 3.12.3 and NumPy 2.3.5.
- A clean CUDA-OFF CMake run passed stage codec, packet-ring, and buffered-`pread` tests and
  recorded five explicit CUDA skips.
- A clean CUDA-ON `sm_89` CMake run passed all eight tests: the three CPU tests,
  materialize-plus-cuBLAS oracle, fused progressive GEMV, registered CUDA packet ring, H2D smoke,
  and exploratory GEMV benchmark smoke.
- `native.cuda_packet_ring` verified byte equality along the canonical padded path from buffered
  pread, through a registered host slot and async H2D, to a compute-stream event wait. It also
  covered pending-slot non-reuse, facade/lease teardown order, and exact-or-fail registration.
  Injected event/stream/device/unregister failures exercised the fail-closed policy; unprovable DMA
  safety and failed unregister terminated with `SIGABRT` rather than recycle or free the slot.
- CUDA `AUTO` with the GPU hidden passed the CPU tests and explicitly skipped all five CUDA tests;
  CUDA `ON` with the GPU hidden failed as required.
- The CUDA driver probe completed with a positive device count.
- A one-entry `io_uring_setup` syscall succeeded.
- A bounded active fio run verified `io_uring + O_DIRECT` on the target ext4 filesystem.
- A standalone CUDA 12.0 build targeted `sm_89` and matched the Python-generated multi-tile fixture
  for every prefix from zero through four. Maximum absolute error was zero for this fixture.
- The batch-one fused direct-decode GEMV matched both the checked Python vectors and the cuBLAS
  oracle at every prefix, including one-hot coverage of every logical weight, base-only operation,
  bias, two-dimensional edge padding, `K=257/513/4096`, and raw FP16 subnormal/max-finite scales.

## Bounded smoke measurements

The active profiler used two 64 MiB NumPy buffers and serialized 256 MiB direct fio jobs with a
1 MiB block size and queue depth 32:

| Probe | Result |
|---|---:|
| RAM copy payload | 25.60 GiB/s |
| RAM read + write accounting | 51.21 GiB/s |
| Direct sequential write | 4.07 GB/s |
| Direct sequential read | 5.59 GB/s |
| Registered pinned H2D | 26.8710 GB/s (25.0256 GiB/s) |

These values verify capability and provide an initial denominator only. They are not HARP-Q
runtime throughput, cold-cache evidence, tail-latency evidence, or a publication result. The CUDA
SDK sample executables `deviceQuery` and `bandwidthTest` were not installed, so HARP-Q used its own
bounded native H2D microbenchmark. That run used a 64 MiB page-aligned allocation registered with
`cudaHostRegister`, 10 warm-up copies, 100 timed copies, CUDA events on a nonblocking stream, and a
12 KiB sampled D2H checksum. Its elapsed time was 249.7444763 ms for the timed volume. A future
size-matched runtime path must reach at least 21.4968 GB/s to satisfy the predeclared 80% H2D gate;
the denominator must be rerun when payload size or background conditions change.

A single-run payload-size sweep used the same registration and event method, with enough iterations
to amortize event setup:

| H2D payload | Timed iterations | Bandwidth |
|---:|---:|---:|
| 4 KiB | 10,000 | 3.2347 GB/s |
| 8 KiB | 10,000 | 5.9374 GB/s |
| 64 KiB | 4,096 | 18.5033 GB/s |
| 256 KiB | 1,024 | 24.2314 GB/s |
| 1 MiB | 256 | 25.9842 GB/s |
| 4 MiB | 64 | 26.6177 GB/s |
| 64 MiB | 100 | 26.8619 GB/s |

This preliminary curve argues against one H2D operation per tiny tile packet: 256 KiB already
reaches roughly 90% of the 64 MiB result, while 4–8 KiB is dominated by per-copy overhead. It does
not settle the container chunk size by itself; the direct-I/O latency curve, cache waste, deadlines,
and copy/compute overlap must be measured jointly.

## Exploratory fused GEMV measurement

The source-linked run used shape `4096x4096`, tile/group `128/128`, prefix two (four stored code
bits), 10 warm-up launches per path, 100 launches per timed repeat, and seven alternating repeats.
Allocation and transfers were outside CUDA-event timing. Median fused progressive latency was
82.872324 us; the matched-naive static-W4 median was 67.3894405 us, for a throughput ratio of
0.813171844. The static-W4 output passed its deterministic CPU reduction-tree oracle with maximum
absolute error zero; the tolerance at that element was `2.07820124e-05`.

This is explicitly `acceptance_evidence=false`: the comparator is a benchmark-local naive W4
kernel, not an optimized production or library-parity baseline. Therefore the ratio neither passes
nor fails the formal 85% gate. The GPU was also driving the desktop; snapshots moved from P8/210
MHz before the run to P2/2745 MHz after it, so clocks and background load were uncontrolled.

## Exact commands and artifact checksums

The CUDA build and tests used:

```sh
cmake -S . -B build/evidence-2a6c481-cuda \
  -DHARPQ_ENABLE_CUDA=ON -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/evidence-2a6c481-cuda --parallel
ctest --test-dir build/evidence-2a6c481-cuda --output-on-failure

build/evidence-2a6c481-cuda/native/cuda/harpq_h2d_benchmark \
  --bytes 67108864 --warmup 10 --iterations 100 --json
build/evidence-2a6c481-cuda/native/cuda/harpq_gemv_benchmark \
  --rows 4096 --columns 4096 --tile 128 --group 128 --prefix 2 \
  --warmup 10 --iterations 100 --repeats 7 --json
```

Raw outputs are ignored under `benchmarks/results/` on the measured host:

| Artifact | SHA-256 |
|---|---|
| `2a6c481-h2d-64m.json` | `192e4a93e53562c67fbdf80e06f598da2e20c866251ed41c42fdb799a272ee61` |
| `2a6c481-gemv-4096-p2.json` | `3771aedb915182c6e992ff1af6d99da970f2c2d01a8f16cb986aa1f4e68a2a5f` |
| `2a6c481-h2d-size-sweep.jsonl` | `1ca5067410ef2c7001cef14eaf7e32ccc6adef8ace604fd695a475cc8cff5fe5` |
| `2a6c481-gpu-snapshot-before.txt` | `0db7066e115d2ca8a794abc8f771ac2efdb42832f35f1422bd3c51640966dbf6` |
| `2a6c481-gpu-snapshot-after.txt` | `c9bf9147097ad08eefbf9222d50f6013f150c4a5397a4bcc926b88122c00e04d` |

The later registered-ring correctness gate used the clean `9cc7dc5` clone:

```sh
make check PYTHON=.venv/bin/python \
  NATIVE_BUILD_DIR=build/evidence-9cc7dc5-cpu NATIVE_CUDA=OFF

cmake -S . -B build/evidence-9cc7dc5-cuda \
  -DHARPQ_ENABLE_CUDA=ON -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/evidence-9cc7dc5-cuda --parallel
ctest --test-dir build/evidence-9cc7dc5-cuda --output-on-failure
```

This was a functional gate only; it produced no new performance claim or benchmark artifact. The
same commit's [CPU reference workflow](https://github.com/ilkergalipatak/harp-q/actions/runs/31330702569)
completed successfully.

## Toolchain note

The installed driver advertises CUDA 13.0 compatibility while the Ubuntu toolkit is CUDA 12.0.
The standalone oracle build uses GCC/G++ 12 explicitly and targets `sm_89`. Before the
PyTorch custom-op phase, select and lock one mutually compatible PyTorch, CUDA toolkit, compiler,
and C++ ABI set; do not treat driver compatibility alone as a complete build-toolchain contract.
