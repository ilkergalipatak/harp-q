# Replication on eight timing-new Mistral histories

Registered before the first GPU launch. Do not change the thresholds
or replace unfavorable prompts after launch. Predecessor:
[full-model profile and three-way clock](MISTRAL_STREAM_PROFILE.md).

* Use the existing pinned 64×64 calibration input only: rows **40–47**.
  Row 4 warms HARP; it is not scored. Check effective 25-token histories
  are distinct and disjoint from rows 0–4 and the older 16–20 clock.
  Timing-new to this full-model two-tier comparison, not unseen by all
  previous research. No downloads, validation split or quality reserve.
* Same hybrid full Mistral-7B-v0.1, 16-token prefill and eight teacher-forced
  decodes, reset both caches for each request. Compare Python verification
  with two native C++ verifier threads, both with identical extents, native
  CRC32C/SHA-256, 1,472/1,536 MiB cgroup high/max, no swap and at most
  2,560 MiB sampled GPU board. HARP uses a 2,560 MiB allocator cap.
* Contemporary llama.cpp b6000 Q4_K_M, 14/33 layers offloaded, eight CPU
  threads, same native 64-position harness, same private GGUF cold-page
  check per process. Compare only aligned positions 15–23: nine forward
  sums and eight decode clocks. Report the remaining positions as outside
  this comparison. Repeat native rows 47 and 40 at the end; repeats
  must have byte-identical complete native raw score files. They do not
  increase the primary sample size. Do not claim end-to-end TTFT or hard
  driver VRAM enforcement.
* Four blocks of two histories, varying the position of the native
  control and alternating which HARP verifier is first. No concurrent GPU
  jobs. Independent processes/scopes; sampled board every 100 ms.
* Internal replication: exact full-vocabulary scores and all 64 KV tensors'
  combined digests per step between HARP arms, fixed IO/H2D bills, limits
  satisfied, >5% shorter median nine-forward sum, ≥6/8 paired wins, and
  non-worse pooled decode p95. Test external timing separately by the
  same thresholds; tag clock differences (native forward vs HARP including
  argmax). Do not claim equal outputs between different quantizers.
* Independently check observed-token HARP loss against the pinned materialized
  high-endpoint graph (max absolute error ≤0.004 nats at every measured
  target). Report actual paired HARP/Q4 pilot PPL, top-1 agreement and a
  descriptive 95% bootstrap interval resampling **eight whole histories**,
  not 72 independent tokens. This is not a journal noninferiority test.

Conditional diagnostic registered while the primary was running:
only if correctness/budgets and the internal timing gate pass but the
external timing gate fails, repeat the **optimized** path with CUPTI on
the same eight requests. No concurrent jobs. Use the pinned CUPTI and
lane libraries. Split the real preadv time and bytes by actual fd
(common, coupled parent/middle, terminal) and partition the observed
fraction of each with no observed device work. Split the enclosing C++
checks into base/middle/tail stages. Divide each source's observed
read+check time by actual bytes read; this is an average for this panel,
not a promised speed benefit from moving the cache. Reconcile categories exactly to host union
minus observed GPU overlap and device H2D bytes exactly to the ledger.
Native CRC/SHA are inside the enclosing C++ check; do not pretend to
measure their individual durations here. Report observer overhead vs
the same unprofiled C++ requests; >10% median perturbation makes this
descriptive, not a decomposition of uninstrumented time. No scheduler
change or synthetic speed projection.

## Result: faster HARP verification, not faster than native Q4

All 18 independent processes passed the same no-swap host and sampled-board
limits. AMD Threadripper PRO 9955WX, WSL2/ext4, physical RTX 4090 GPU 0;
configuration and replay below. Cold GGUF checks passed in all ten native
processes. The two extra runs reproduced their complete 64-position native
score files byte-for-byte. The repeats are not included in the timing table.

| Engine / verifier | Median nine-forward sum (s) | Decode median (ms) | Decode p95 (ms) | Guest GiB/request | Peak host (B) | Sampled board (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| HARP, Python orchestration + native crypto | 21.703 | 2,144.31 | 2,824.94 | 21.639 | 1,494,626,304 | 2,538 |
| HARP, C++ with two verifier threads | 16.719 | 1,684.75 | 2,108.99 | 21.639 | 1,495,203,840 | 2,538 |
| llama.cpp Q4_K_M (14/33 layers on GPU) | **11.532** | **1,130.04** | **1,176.73** | **20.483** | 1,545,601,024 | 2,370 |

**Internal pass:** −22.97% median forward sum, 8/8 paired wins,
−25.34% p95 with equal packet bytes and integrity checks. All 72 paired
measured full-vocabulary score vectors and combined active-KV hashes
matched between HARP arms. Each also passed the archived warm-row checks.
Extra verifier concurrency is charged to the same host, not free CPU time.
**External fail:** +44.98% forward sum, 0/8 wins, +79.22% p95 vs native.
This is batch-one teacher forcing, not free generation or end-to-end TTFT.
Guest read bytes are not physical NAND traffic. In decode alone HARP
read 2,297.06 MiB/step vs native's mean 2,329.55; that modest saving
did not produce lower latency, and the nine-forward total favored native.
The HARP forward includes cache transitions and an argmax; the native
clock stops at its forward/synchronization boundary. The board sampler
runs outside HARP's cgroup but inside native's. The same limits were
checked; process accounting is not identical.

On 72 observed next-token targets, PPL (lower is better) was **22.256**
for HARP vs **21.795** for native, a relative **+2.12%**. Paired
history-bootstrap 95% interval **[−2.18%, +6.37%]**, top-1 agreement
68/72. HARP's observed-token loss differed from its independent
materialized high endpoint by at most 0.00001074 nats. Correct execution
of HARP is not equivalence to a different quantizer. The small calibrated
panel supports neither quality superiority nor a +1% noninferiority claim.
No reserve, weights, datasets or extra GPUs were used.
[Primary evidence identities](evidence/mistral-fresh-verifier.sha256).

## Conditional result: where the optimized path waits

Four fresh C++/CUPTI scopes, same eight requests. All passed; peak sampled
board 2,552 MiB, allocator reservation 2,153,775,104 B, maximum host
peak 1,520,185,344 B, zero cgroup high/max events. All 72 forwards
matched the uninstrumented scores/KV, returned syscall bytes and H2D
accounting (211,506,167,808 actual H2D bytes; 613 expansion kernels per
forward). Decode median 1,698.91 ms: **+0.84%** observer perturbation,
inside the preregistered 10% limit.

| Read and verification source | Mean ms/decode | Of these, ms with no observed GPU work | ms per actual MiB | ms per MiB with no observed GPU work |
|---|---:|---:|---:|---:|
| Common projections (read + common SHA) | 336.17 | 317.33 | 0.590 | 0.557 |
| Coupled base/middle (read + both stage checks) | **826.13** | **729.21** | 0.518 | 0.457 |
| Terminal residual (read + terminal check) | 100.08 | 99.98 | **0.763** | **0.762** |

Mean wall 1,706.49 ms/decode: 1,262.38 ms in observed host calls,
378.10 ms in observed device activities, **115.87 ms in both** and
181.88 ms unassigned. This is wall-time coverage, not CPU utilization.
Host calls include storage wait. The three no-device durations sum to the
host union minus overlap (before rounding); timings inside the native
CRC/SHA check are not individually observable. CUPTI captured 150.73 ms
H2D, 137.72 ms expansion and 89.64 ms other compute per decode.

**Implication for placement:** the largest absolute uncovered interval
was the coupled group, but terminal was costliest **per byte read**.
Every request read terminals on decode steps 1, 2, 3, 7 and 8; the GPU
cache served steps 4–6. Coupled and common misses were present on all
eight steps. Per-byte rank is therefore not per-byte-of-RAM benefit.
Next screen one equal-byte transfer of **verified, first-use extents**:
identify the actual common donors and residual recipients, count avoided
and introduced reads separately for prefill, each decode and release,
and account for simultaneous host allocations. Keep current placement
as control. Reject a layout that cannot realize the declared bytes,
dependency proofs, or exact score/KV state. Only a real interleaved,
unprofiled A/B within the same caps can establish a latency improvement.
No serving placement was changed in this run.

Replaying the primary report, this profiler report **and** the older
Python-verifier profiler report produced byte-identical JSON. WSL leaf
`groups.THS3uN/panel.KiZSkA/optimized.1wa45h/verified`; raw traces
and scores remain private. [Profile evidence identities](evidence/mistral-optimized-spans.sha256).

## Replay and provenance

Use the private WSL environment and sealed packs from the [two-thread
clock](MISTRAL_STREAM_PROFILE.md). All benchmarking is batch one on
physical RTX 4090 GPU 0 (driver 610.88, WSL2 6.6.87.2/ext4), Torch
2.7.1+cu126, FP32/TF32 off. No active KV is paged to storage. This
is the previously validated **hybrid high endpoint**; resident
capacity still changes within a request but precision is not lowered
for this verifier comparison. Common weights use native-derived Q4_K,
Q6_K or F32; the whole model is not uniformly HARP-quantized. Do not
credit a clock gain to a change in language modeling or to adaptive
precision selection.

1. Set `GQ` to the prior three-way clock, `RC` to the reclaim study,
   `RT` to the materialized high study, `I` to its pinned development
   IDs and `ROOTR` to the private WSL fixture root. Use a fresh `FR`
   directory under `GQ`. Stage the six sources named in the launcher's
   design receipt in `FR`; also stage the auditor and `replication_quality.py`.
   Put `FR:GQ:RC/host:RC` (expanded paths) before the earlier sealed
   import directories. Work from `FR`; export those variables and keep
   the original GPU UUID mask. Run `"$py" -u launch_lane_replication.py`.
   It validates the GGUF/CRC/crypto/verified group library and creates
   independent exclusive cells. Never resume a partial cell as a new run.
2. Run `"$py" audit_lane_replication.py "$FR" "$GQ" "$RT/quality" "$I"`.
   Keep full scores and KV digests private. Numbers come from the
   individual receipts, not process launch-to-exit durations.
3. [Import resolution and package identities](evidence/mistral-fresh-sources.json)
   cover 28 named first-party modules, the vendored GGUF reader, and
   five installed distribution versions. Run `record_replica_sources.py
   "$ROOTR" --verify sources.json` with the same primary import path.
   This is a reconstructed source map for the recorded fixture tree,
   not a full transitive environment lock or a runtime import trace.
4. Only for a qualifying internal win and external miss, set `OP` to a
   fresh directory, keep `SP` pointing at the original CUPTI library, and
   put `OP` before `FR` on the import path. Stage `run_stream_spans.py`,
   `stream_spans.py`, `audit_stream_spans.py`, `launch_replica_spans.sh`
   in `OP`. Export `py FR GQ RC SP OP`, run `bash launch_replica_spans.sh`
   in `OP`, then `"$py" audit_stream_spans.py "$OP" "$FR" --fresh-pin
   "$(cat "$OP/parent.sha256")"`. Profile overhead and board limits are
   audited separately from serving clocks.
