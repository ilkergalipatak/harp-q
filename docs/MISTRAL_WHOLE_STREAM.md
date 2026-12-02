# Mistral under a whole-graph allocator limit

Use only the existing WSL2 GPU 0 study. Does streaming all 160 shared
projection matrices, as well as the 64 gate/up matrices, preserve the
sealed high-policy graph under a 2,560 MiB PyTorch allocator limit?
No new model, other GPU, or new evaluation windows. No quality promotion.

Freeze these controls before comparing the clocks:

- Full Mistral-7B-v0.1, all 32 blocks; leave 67 vocabulary/norm tensors
  in FP32. Active KV never leaves the device for execution. For evidence
  only, hash the scores and KV **after** each timed forward. Stream from
  WSL ext4 using direct reads; guest I/O counts are not NAND writes/reads.
- GPU qualification: compare every one of the 227 common tensors to
  the independent native/vendor FP32 digest; undo HF rotary ordering
  for the hash. Only the fixed 67 may be resident during the serving run.
  The other 160 expand into the existing gate workspace on the same stream.
- Two fresh 4 GiB/no-swap scopes; reject a 2,561 MiB Torch allocation
  before loading the model. Original high endpoint at every position,
  with 0 → 210 → 0 MiB retained. Warm history 4 in each; measure original
  rows 0–3 in batch one, 16-token prefill and eight teacher-forced decode
  steps. Compare all 54 score and KV signatures to the original high
  receipts; charge recurring direct I/O per measured forward.
- External control: pinned b6000 Q4_K_M, 14/33 layers on GPU (the
  previously registered partial offload), same four rows, in two orders
  and fresh 4 GiB/no-swap scopes. Report the first eight single-token
  decode intervals per row; require complete finite scores and per-row
  repeated-score identity. Report both rounds. No cold-TTFT claim.
- Compare total GPU use against a **sampled** 2,560 MiB board threshold
  with a 100 ms poll. Report a failure if exceeded; do not adjust the
  threshold afterwards. This is not a hard board limit on either engine:
  the hard Torch allocation test does not constrain llama.cpp/driver
  memory. WSL is not a substitute for a native hard-cap experiment.

Repeat the same qualification, two HARP scopes and eight native scopes
at **1,536 MiB host/no swap**, with no algorithm or placement change.
The nominal combined allowance (4 GiB including the sampled board ceiling)
is smaller than the 4,368,439,488 B GGUF. Verify private native GGUF
file pages are cold before every native process. Run the tight control
under the same acceptance rules; an OOM, timeout or mismatched score is
a result, not grounds to silently shrink the workload.

## Results with 4 GiB host memory

Mistral-7B-v0.1, WSL2 ext4, physical RTX 4090 GPU 0, driver 610.88,
Torch 2.7.1+cu126 FP32 (TF32 off), batch one. Exact identity for all
227 common weights and all **54** last-position full-vocabulary and
complete KV hash pairs, including warmup. No model, dataset or toolchain
download. This is a **hybrid** graph: the experimental progressive
gate/up weights use the previously verified high endpoint, while common
weights retain their original Q4_K/Q6_K or F32 representation. This is
not evidence that every tensor used a newly invented quantizer.
The runtime file-open guard recorded only `common.pack`,
`coupled.pack` and `tail.pack`. The original GGUF was not a HARP fallback.

| Same four measured histories | HARP, all 224 block projections streamed | Native Q4_K_M, 14 of 33 layers on GPU |
|---|---:|---:|
| Median decode, ms | 3,596.55 | 60.88 / 63.39 (two rounds) |
| p95 decode, ms | 3,719.77 | 86.81 / 90.03 |
| Peak sampled board, MiB | 2,262 | 2,370 |
| Peak host cgroup, bytes (includes file cache) | 1,860,681,728 | 4,294,967,296 |

The HARP median charged request was 31.779 s. Startup read 182,312,960
packed bytes for vocabulary/norms, holding 1,049,640,960 B expanded.
On every measured forward, exactly 160 common reads totaled 2,071,461,888 B.
With the gate/up packets, the nine forwards read 35,026,108,416 B per
request. The largest PyTorch reservation was **1,864,368,128 B**,
down from 14,734,589,952 B on the prior same-output panel. No full
decoded model in RAM or VRAM is needed for these outputs.

The partial-offload control uses eight CPU threads, a 256-token context
capacity and a 128-token maximum batch. Its clock includes decode/sync
and score access; HARP includes an argmax and synchronizes before stopping
the clock. Do not quote an exact cross-engine speedup. Native Q4 is
practical and much faster here, including
after verifying cold GGUF pages before each model process. Its measured
decode starts *after* model initialization/prefill. All 64 × 32,000
native logits were finite and repeated exactly for each input across
orders. Against the earlier external Q4 reference on the 36 observed
targets, top-1 agreed 33/36 and maximum observed-token NLL difference
was 0.322 nats. Do not claim exact equivalence of native execution
modes, or compare HARP and Q4 logits by the same-weight digest test.
No confidence or model-quality gate can be established by these four inputs.

## Reproduction

Use the CUDA host and existing [first-use high reference](MISTRAL_KV_CROSSOVER.md).
The private leaf is `first-use.OqpVyS/kv-crossover.pIeFZr/whole-stream.RD2Km8/`.
Offline, verify the pinned common index, then use
`harpq.thin_common.extents(meta["rows"], meta["size"])` and
`certify(pack_path, extents, meta["pack"])`. Write that returned mapping
with `json.dumps(seals, sort_keys=True)` (no trailing newline); the runner
requires SHA-256 `d571e9fc92d2d31b29cd7d259bddd4c3db41eb3acd3955e69f2203cfedc7d1ca`.
This packaging scan is offline, not a hidden runtime load.

Set `DTH` to the directory containing this seal file, `F` to the original
first-use study, and preserve its pinned Python environment and GPU UUID.
In fresh output directories and separate registered systemd no-swap scopes:

1. Run `scripts/certify_thin_common.py` to compare expanded common weights.
2. Run `scripts/run_thin_mistral.py 0` then `1`; use `--archive-worker`
   only for the original on-host gate/up implementation. Record
   `uuid,memory.used` from GPU 0 at 100 ms to the study's `board.csv`.
3. Verify `qfour/model.sha256` for the private Q4 fixture, then run
   `scripts/run_thin_qfour.py PERIOD ROW` in `qfour/PERIOD.ROW`. Before
   **each** process, use `budget_scope.cold_private` on the private GGUF
   only; write the count to `cold-pages`. All six toolchain artifacts
   (the executable and five libraries) are checked on the host.
4. Run `scripts/audit_thin_mistral.py STUDY CONSTANT_PANEL INPUT_IDS NATIVE_Q4_REFERENCE`.
   The audit recomputes both clocks, checks the original score/KV digests,
   native raw arrays, actual guest bytes, board samples, and scopes.
   For the tight run export `THIN_HOST_MIB=1536`, set systemd's
   `MemoryMax=1536M` and use `--host-mib 1536` at audit.

[Original on-host code, scope and audit identities](evidence/mistral-whole-stream.sha256).

### Registered follow-up: put freed GPU bytes to work

In the 1,536 MiB host experiment only, keep both vocabulary matrices in
their original packed form on GPU. Expand only requested embedding rows;
expand the output head in four 8,000-row tiles into the existing gate
workspace. Reserve up to 1,024 MiB for first-use admission of compressed
common projections. In model order, keep a matrix only if the whole
extent fits the remaining quota: **87 extents, 1,073,479,680 B**. No prompt
or timing information enters this selection. Empty this cache at every
request boundary; the first prefill pays for all 160 reads, later steps
pay for 73. No uncharged warm fill. The residual quota is still 0 → 210 → 0.

Use the same two scopes/four histories, host cap, allocator rejection
witness and sampled board threshold. Stop on *any* score or KV mismatch;
do not silently relax to close-enough logits if tiled head arithmetic
differs. Require exactly 26,438,270,976 guest bytes per measured request.
For a latency improvement against the **thin HARP** control require >5%
shorter median charged request, at least 3/4 prompt wins and non-worse
p95 decode. Passing this gate is not beating native Q4. Replay with
`scripts/run_packed_thin.py BLOCK` in two separate 1,536 MiB scopes;
`scripts/audit_packed_thin.py STUDY TIGHT CONSTANT INPUTS NATIVE`
first re-audits the uncached tight comparison, then checks each frame
and each billed step against it. Never run the two model workers concurrently.

## Results under 1,536 MiB host / no swap

| Same four requests, batch one | Stream all common projections | Packed vocabulary + first-use cache | External Q4, 14 GPU layers |
|---|---:|---:|---:|
| Charged request median (s) | 31.577 | **23.562** | Not on this clock |
| Decode median (ms) | 3,567.60 | **2,402.17** | 1,010.50 / 1,010.87 |
| Decode p95 (ms) | 3,661.03 | **2,940.94** | 1,056.31 / 1,055.23 |
| Guest direct reads per 9-forward request (GiB) | 32.621 | **24.623** | Not instrumented |
| Peak sampled board memory (MiB) | 2,262 | 2,538 | 2,370 |
| Peak host memory (B) | 1,082,937,344 | 1,082,945,536 | **1,610,866,688** |

**Accepted: both HARP routes.** Each independently matched all 54 score
and complete KV hash pairs from the original high policy. The packed
variant cut request time by **25.38%** (4/4 wins), median decode by
32.67%, and p95 by 19.67%. It read 8,587,837,440 B less per request
(24.52%) and passed the registered gate against streamed HARP. It uses
more GPU memory within the same ceiling; it is not an equal-*usage*
comparison. GPU startup allocation fell from 1,519,665,664 to 652,337,664 B;
peak reservation rose from 1,864,368,128 to 2,153,775,104 B after real cache
admission. Each measured prefill paid for 160 common extents, each later
forward paid for 73. No new data or held-out language-quality result.
Do not attribute all latency gain to only one of the two implementation changes.

**Rejected: strict external tight-budget comparison.** All eight native
processes finished with no OOM, verified `memory.max=1610612736`,
`memory.swap.max=0`, and passed the sampled board threshold. All eight
full score files matched their corresponding 4 GiB runs byte-for-byte.
Nevertheless kernel `memory.peak` exceeded the actual limit in four:
period/row 0/2 by 248 KiB, 0/3 by 244 KiB, 1/2 by 148 KiB, 1/3 by
224 KiB. The other four reached but did not exceed the limit. Native
timings are **descriptive**, not a qualifying frontier point. Even
descriptively they favor native Q4. The ordinary strict audit still
rejects these original receipts. `--host-mib 1536 --record-verdict`
verifies every other check and records `qualified_comparison: false`
in `tight/report-with-verdict.json`; no receipts were altered or rerun.

**Decision:** it is now demonstrated that the full dense model can run
on demand without loading all its weights at once, and that spending
freed GPU capacity on compressed first-use packets helps this workload.
It is *not* demonstrated that HARP beats a strong external inference
engine. Before a journal claim, register a fresh symmetric trial with
reclaim headroom for both arms, unchanged maximum and no allowed peak
overshoot, and qualify total device limits on hardware that enforces
them. Prioritize removing the remaining approximately 2.5–2.7 GiB of
reads per decode after the initial common-cache fill; neither these four calibration requests nor a
different model family's results substitute for that comparison.
