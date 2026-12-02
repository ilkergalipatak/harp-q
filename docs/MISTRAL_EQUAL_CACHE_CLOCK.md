# Equal 210 MiB GPU cache: frozen Mistral clock

Compare the independently confirmed even-layer HQLAN001 policy to two
strong static **streaming** controls on the same full eager FP32 graph:
SQ3A0001 and the exact native Q4_K gate/up blocks from the pinned GGUF.
Copy the latter losslessly into paired 128-row stripes for aligned direct
reads. This is native **weight format**, not llama.cpp serving throughput.
Do not reopen confirmation text: use four calibration-A prompt histories.

Each fresh process admits only its own 210 MiB packed device cache.
HARP holds even-layer terminals after checking their ancestors; the two
static readers retain exactly the first 210 MiB of their packed stream.
Split and independently authenticate the one partial Q4 stripe at that
boundary. No other private gate/up cache; common 227 tensors and KV on
GPU. One 16 GiB PyTorch cap and 4 GiB no-swap host scope per process.
Check every gate/up matrix against an independent oracle outside timing,
then check each timed output against its method's archived reference.

Two time blocks (resident, three, four; four, three, resident). Per arm
and block: fresh process, cold cache admission and first request on warmup
row 4; then matched measured rows 0–1 or 2–3. Each request has a 16-token
prefill and eight single-token teacher-forced decodes. Report graph
startup to first argmax, isolated cache fill, ready TTFT, median/p95
decode, per-prompt medians, actual guest bytes, direct calls and peaks.
Process-cold, not machine reboot or flushed SSD controller. Bank conversion
is an offline cost, not charged per request.

Decision before timing: claim a pilot latency advantage *against a named
control* only for >5% lower median decode, no worse ready TTFT/p95 and
at least 3/4 lower prompt medians. Report both controls and startup costs
regardless. A byte saving alone is not a speedup.

### Follow-up attribution protocol (not a serving clock)

To distinguish storage wait from unpacking, time a separate fenced sweep
of all gate/up weights, unchanged 210 MiB cache per method. One private
process per method. Warm one full sweep, then measure two. Per eight-stripe
group synchronize at boundaries and split (1) the source path including
authenticated reads, staging and H2D, (2) device expansion and layout into
the same FP32 work buffer. Also record elapsed time *inside* the actual
`preadv` syscall (a subset of 1). Check the same physical read receipts.
Do not run two GPUs/workers concurrently. These numbers explain this
implementation; they exclude the model graph and are not subtractable
from serving latency. No quality parameters are changed.

### Frozen follow-up: single-pass expansion

If expansion is a bottleneck, replace **all three** multi-operation
expanders by one device pass per stripe group. It must write the existing
FP32 work buffer directly; GEMM, packet integrity, file access and the
cache policy stay unchanged. Gate on exact CPU hashes of all 192 matrices
before any serving timing. Repeat the same six-scope clock, order and
decision rule; keep the eager results. Record JIT preparation separately;
do not describe this as fused GEMV or as evidence for a native inference
server. No additional model downloads.

## Eager full-graph result

Mistral-7B-v0.1, batch one, Windows/WSL2 guest ext4, physical RTX 4090
GPU 0, driver 610.88, PyTorch 2.7.1+cu126, deterministic FP32, TF32 off.
Four prompts/32 measured decode steps per method. The 210 MiB constraint
is **packed device cache**, not total VRAM; common graph weights alone
occupy 13,934,542,848 B. Observations are correlated within requests;
p95 is descriptive, not a production tail guarantee.

| Eager clock | HARP resident | Static three-bit | Native Q4_K weights |
|---|---:|---:|---:|
| Ready first token, ms (median) | 2,066.09 | 1,393.78 | 1,663.89 |
| Decode, ms/token (median) | 2,060.08 | 1,388.82 | 1,670.39 |
| Decode p95, ms | 2,114.69 | 1,445.56 | 1,721.37 |
| Guest gate/up reads per forward, MiB / calls | 1,596 / 896 | 1,358 / 388 | 1,806 / 402 |
| Cold packed-cache fill, MiB / calls | 1,008 / 672 | 210 / 60 | 210 / 47 |
| Cache fill in two processes, ms | 940 / 953 | 188 / 197 | 180 / 181 |
| Model open to first argmax, s | 22.38 / 22.41 | 20.55 / 20.87 | 20.89 / 20.74 |
| Reserved device peak, B | 14,877,196,288 | 14,881,390,592 | 14,814,281,728 |
| Guest host peak, B | 1,338,417,152 | 1,227,632,640 | 1,180,626,944 |

Median decode by prompt (rows 0–3, ms): HARP 2,064 / 2,054 / 2,056 / 2,059;
three-bit 1,393 / 1,392 / 1,388 / 1,386; Q4 1,680 / 1,660 / 1,669 / 1,671.
HARP read 11.63% fewer gate/up bytes than Q4 yet was **23.33% slower**;
vs three-bit it read 17.53% more and was **48.33% slower**. Zero prompt
wins against either. No allocator/cgroup budget violation or OOM; same
GPU KV shapes and every top-1 matched each arm's archived reference,
maximum target-logit/log-partition error 0.0000210. Per-forward bytes
are guest direct-I/O bytes, not physical SSD-controller telemetry.

Independent of timing, the [disjoint quality study](MISTRAL_LANE_TAIL_RESIDENCY.md)
found PPL 12.26491 (HARP), 12.22869 (external Q4), 12.45037 (static three).
Do not silently substitute that external implementation for the timed
Q4 eager graph. The result is a quality/I/O tradeoff, not a speed win.

### Where time went in the fenced sweep

Two measured sweeps after warm-up, means in ms for all 32 layers; the
source column includes the syscall column. No GEMM or serving graph.

| Method | Source incl. staging / H2D | Of which preadv | GPU expansion + layout |
|---|---:|---:|---:|
| HARP resident | 1,557.92 | 499.71 | 780.25 |
| Static three-bit | 1,202.53 | 337.21 | 291.42 |
| Native Q4 | 1,491.45 | 367.14 | 219.23 |

HARP's largest observed disadvantage vs Q4 in this isolated path was
expansion/layout (~561 ms difference), not the source path (~66 ms).
The source path still made more than twice as many direct reads while
moving less data. The timers fence each group, so they must **not** be
subtracted from end-to-end decode times.

## Single-pass result: gap narrowed, no latency gate passed

The one-pass GPU kernel expands the same bytes directly into the same
FP32 gate/up buffer; it is **not** a fused matrix multiplication. The
learned path also keeps 256 KiB of signed channel ranks as decoder
metadata (counted in allocator peak, not part of the packed cache).
All three implementations passed a new, independent 192-matrix
bitwise identity check before timing. All six process receipts passed
the same admission, top-1, score, per-forward byte/call and KV checks.
No fresh language sample or extra model. Same configuration and sample
counts as the eager experiment; new isolated scopes in reversed blocks.

| Single-pass clock | HARP resident | Static three-bit | Native Q4_K weights |
|---|---:|---:|---:|
| Ready first token, ms | 1,886.24 | 1,328.62 | 1,620.55 |
| Decode median, ms/token | **1,628.50** | **1,259.83** | **1,580.49** |
| Decode p95, ms | 2,180.75 | 1,307.93 | 1,638.47 |
| Guest gate/up per forward, MiB / calls | 1,596 / 896 | 1,358 / 388 | 1,806 / 402 |
| Cache fill in two processes, ms | 969 / 946 | 191 / 187 | 180 / 183 |
| Model open to first argmax, s | 22.78 / 22.85 | 20.91 / 20.44 | 20.72 / 21.01 |
| Device reserved peak, B | 14,740,881,408 | 14,745,075,712 | 14,745,075,712 |
| Guest host peak, B | 1,162,477,568 | 1,165,414,400 | 1,167,552,512 |

Median decode by prompt (ms): HARP 1,644 / 1,651 / 1,604 / 1,630;
static three-bit 1,260 / 1,254 / 1,273 / 1,251; Q4 1,588 / 1,583 /
1,596 / 1,566. HARP medians were lower than in its own eager study
(aggregate **−20.95%**); Q4's and three-bit's also fell (−5.38% and
−9.29%). These before/after trials used the same prompts but were not
interleaved across kernel versions. HARP still took **3.04% longer than
Q4** and **29.26% longer than static three-bit**, winning 0/4 prompt
medians against either. Its p95 got 3.12% worse vs its own eager p95.
The six slowest HARP decode observations spanned all four prompts, not
just one unlucky request. At 32 observations this is not a causal tail
diagnosis. Maximum absolute archived-score error remained 0.0000210.

Next matched test: physically place each eight-stripe parent group next
to its middle group. Keep parent-only reads possible, independent
parent/child authentication, 210 MiB of cached terminals and the same
single-pass kernel. Test whether 448 rather than 896 recurring direct
reads, at the same 1,596 MiB, improves both median and p95 against the
separate layout **and** both static controls. Do not claim physical NAND
traffic, a second-budget win, or a cross-family win from the current data.

## Reproduce

Use a fresh private WSL directory `EQ` as cwd; inherit the data pins and
environment from the [resident study](MISTRAL_LANE_TAIL_RESIDENCY.md),
with `RT` its root, `S` the three-bit bank, `G,L,C,B,P,I,R` as in that
study. Put `src`, `scripts`, the GGUF Python package and pinned libraries
on the respective paths. Keep deterministic cuBLAS configuration and the
physical GPU-0 UUID, not an unrestricted four-GPU mask. In separate
`systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0` scopes:

1. Run `scripts/clock_equal_cache.py pack` then `identity`. The native
   repack is offline, lossless and 2,113,929,216 B; its 3,585 authenticated
   extents include the single stripe split at the exact cache boundary.
2. Run `run resident 0`, `run three 0`, `run four 0`, then `run four 1`,
   `run three 1`, `run resident 1`; every invocation a fresh process.
   Run `audit` after all six. For the diagnosis run
   `scripts/profile_equal_cache.py ARM` once per arm on that same bank.
3. For the single-pass trial create a separate empty directory, link the
   same three immutable four.{pack,idx,json} bank files into it, change
   cwd and EQ to it. Use `--single-pass` **before** `identity` and each
   `run`. Triton 3.3.1 was already installed on WSL. Cache-fill timings
   exclude first kernel use; process-cold first-token timings include
   process-local first use (compiler disk cache may already be warm).
   The compiler uses the public [Triton JIT execution model](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html);
   none of the published latency numbers come from the tutorial.

No private weights or per-token arrays in Git. The [receipt identities](evidence/mistral-equal-cache-clock.sha256)
refer to the original private WSL study, not to nondeterministic timings
reproduced later. The WSL study used the worker code already present there
and stand-alone experimental drivers; the scripts here implement replay.
Timed startup includes validation/open of the pinned GGUF and loading the
common weights. The isolated cache-fill timer is a subset of that startup.
