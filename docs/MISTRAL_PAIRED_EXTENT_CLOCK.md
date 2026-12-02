# Paired parent/middle extents: frozen four-way Mistral clock

Hypothesis: adjacent groups of eight parent and eight middle stripes let
one aligned vectored read replace two without changing quantization. The
terminal stream remains separate. Do not disable CRC32C, SHA-256 or the
ancestor checks. A parent-only request must not fetch a child. Preserve
two separate H2D copies, the FP32 expansion kernel and 210 MiB GPU cache.
Use only the WSL-local weights and calibration A; no fresh quality data.

Build one derived 1,596 MiB file. Check both source digests and recover
them by splitting the new file. Verify all 64 paired GPU matrices against
the independently sealed resident oracle, and validate a real parent-only
direct read and orphan rejection. Cold cache admission still does separate
parent, middle and terminal reads (1,008 MiB, 672 calls) and closes the
terminal FD. Warm HARP: 1,596 MiB, 448 calls paired vs 896 separate.

Same WSL GPU 0, 4 GiB no-swap host / 16 GiB device allocator bounds,
same 227 common tensors and GPU KV as the [single-pass trial](MISTRAL_EQUAL_CACHE_CLOCK.md).
Use **fresh scopes for every arm**, not the historical clocks. Order:
paired, separate, Q4, SQ3; reverse for block two. Warm row 4, measured
A rows 0–1 then 2–3; 16-token prefill + 8 teacher-forced decode steps
each. Check output against its own reference, and require identical
HARP top-1 and numeric score witnesses for both layouts at every step.
Decision vs each named control: >5% lower median decode, non-worse p95
and ready TTFT, at least three of four lower prompt medians. Report
startup separately and all three comparisons. Correlated small panel;
no family-wide or publication claim.

## GPU 0 result: real four-way comparison

Mistral-7B-v0.1, RTX 4090 GPU 0, driver 610.88, WSL2 guest ext4,
PyTorch 2.7.1+cu126, Triton 3.3.1, deterministic FP32, TF32 off, batch 1.
Four A prompts and 32 measured decode steps per arm, excluding the two
cold-admission requests. All eight scopes passed the admission and memory
checks. For every ready forward `/proc/self/io` guest read bytes equaled
the authenticated gate/up stream. These are not physical NAND counters.
The native Q4_K and SQ3 weights ran on the **same graph**, not llama.cpp.

| Measured | Paired HARP | Separate HARP | Native Q4 | Static three-bit |
|---|---:|---:|---:|---:|
| Ready first token, median ms | 1,538.56 | 1,957.21 | 1,601.52 | 1,340.50 |
| Median decode, ms/token | **1,429.71** | **1,628.39** | **1,576.45** | **1,262.06** |
| p95 decode, ms | 1,468.98 | 2,182.68 | 2,363.34 | 1,297.32 |
| Guest gate/up per forward, MiB / direct calls | 1,596 / 448 | 1,596 / 896 | 1,806 / 402 | 1,358 / 388 |
| Packed GPU cache, MiB | 210 | 210 | 210 | 210 |
| Cold cache fill, MiB / direct calls | 1,008 / 672 | 1,008 / 672 | 210 / 47 | 210 / 60 |
| Cold cache fill, ms (two scopes) | 924 / 922 | 974 / 976 | 187 / 180 | 190 / 188 |
| Model-open to first argmax, s | 22.59 / 22.45 | 22.64 / 22.60 | 21.61 / 21.78 | 20.67 / 20.40 |
| Device reserved peak, B | 14,740,881,408 | 14,740,881,408 | 14,745,075,712 | 14,745,075,712 |
| Guest host peak, B | 1,164,652,544 | 1,162,596,352 | 1,167,769,600 | 1,165,307,904 |

**Registered result:** vs separate HARP the median fell 12.20%, p95
32.70%, ready first token 21.39%, with 4/4 prompt medians lower. Vs Q4
the respective reductions were 9.31%, 37.84%, 3.93%, also 4/4: passes
both pilot gates. Vs static three-bit, median **increased** 13.28%, p95
13.23%, ready first token 14.78%; 0/4 wins: fails. Process-cold HARP
first token was still slower than Q4. Do not call this a universal win.

The Q4 p95 needs replication: Q4 prompt 2 had median 2,348 ms, unlike its
other three (1,556 / 1,554 / 1,580 ms for prompts 0 / 1 / 3). Paired
HARP prompt medians were 1,421 / 1,427 / 1,435 / 1,435 ms in original
order. Its gains in prompts 0 / 1 / 3 were respectively 8.67%, 8.16%,
9.15%; the median advantage is not solely a win on prompt 2. The earlier
[single-pass Q4 clock](MISTRAL_EQUAL_CACHE_CLOCK.md) had p95 1,638 ms.
Four correlated requests do not establish a stable deployment tail.

The inverse layout recovered both original pack digests. Checking the last
parent-only group issued one 2.5 MiB direct read, zero child reads;
both orphan requests were rejected. All **256** device matrix hashes
matched their independent references. All **54** paired-vs-separate
last-position full-vocabulary logit vectors matched bitwise, including
both warmups; maximum absolute archived-score error across arms 0.0000210.
This is a systems gain at a [previously quality-confirmed operating point](MISTRAL_LANE_TAIL_RESIDENCY.md),
not another independent quality experiment.

## Stronger falsification control (registered before opening the timings)

Even a win here would not isolate the value of *progressivity*. On this
fixed schedule a static mixed model can store native Q4 on the 16 even
layers and the exact frozen learned-middle representation on the 16 odd
layers. Its gate/up payload is `(2,016 + 1,596)/2 = 1,806 MiB`; at 210
MiB of packed cache its ideal recurring payload is **also 1,596 MiB**.
This is accounting, **not a measured latency**. Test it as an exact-quality
control before claiming that the progressive format itself is responsible
for a win. Require all 64 matrices and per-step logits to match; no tuning
on the independent language panel. When evaluating a subsequent *changing*
budget, let that control evict/prefetch too and charge equivalent transitions.
Static fallback at another precision is not automatically impossible.

The [static twin witness](MISTRAL_STATIC_LANE_TWIN.md) subsequently
matched all 64 real gate/up matrix identities. Its prospective 398 calls
at the same bytes are a construction, not a measured result. Benchmark
the twin and replicate timing on fresh requests before paper-level claims.

## Reproduction

Use the [equal-cache WSL environment](MISTRAL_EQUAL_CACHE_CLOCK.md), including
the pinned single-pass GPU kernel. Make a new private `EQ` directory on
the same ext4 volume and link the prior `four.pack`, `four.idx`, `four.json`
into it. Do not snapshot or duplicate all model weights. In separate 4 GiB
no-swap scopes on physical GPU 0 run `scripts/clock_paired_extents.py pack`
then `identity`; then `run ARM BLOCK` in the order above (CLI arm names:
`paired`, `resident`, `four`, `three`). Run `audit` after all eight processes.
The tracked Python/Triton code is the replay implementation. The original
WSL experiment reuses the installed graph and kernel; its private workers
and receipts are identified by hashes. An initial run failed to serialize
a NumPy scalar; its partial JSON was archived and is excluded. All eight
timing scopes were started fresh with score scalars converted explicitly
before exclusive receipt creation.

Private WSL study: `equal-clock.7XBjgU/paired.Ux1VDl`.
[Only receipt identities and implementation seals are tracked](evidence/mistral-paired-extent-clock.sha256).
