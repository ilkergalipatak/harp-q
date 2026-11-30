# Granite: physical RAM/GPU prefix retention (registered before runs)

Keep the sealed HQRG3201 model, dynamic top-two refinements, GPU 0, and
the two fixed seven-ID histories from the [zero-cache clock](GRANITE_RTN_MIXED.md).
No new training or test data. Freeze placements from *all eight* routed IDs
on development B only (or control: seeded permutations, seed 620417).
Cache only the complete first three stages of the two expert projections.
Never preload, silently drop a selected refinement, cache a decoded weight,
or retain the fourth stage. GPU and ordinary RAM expert IDs are disjoint.
Use 0/0, 2/4 and 4/8 GPU/RAM slots per layer (0/0, 58.5/117 and
117/234 MiB compact-payload caps). The two projections are stored on demand
separately. Caches and KV reset at the start of **each** request; validated
hash metadata and the shared BF16 core may stay resident.

First qualify five cells: zero, both frequency budgets, both seeded controls.
At every position, layer, selected expert and projection audit the file and
H2D bytes, depth and *prior* tier; first touches pay full price. On a GPU
W6 hit, read/upload only the W8 extension when needed. On a RAM hit, read
only the extension but upload the whole requested compact prefix. Compare
every logit hash and ordered choice with the independently sealed dense
oracle, and compare peak retained payload with the independent trace replay.
For a placement traffic win require both byte counters lower than both zero
and capacity-matched seeded, **for each request and at each budget**.
Do not substitute the earlier 64-position forecast for these 7-step results.

If physical parity and traffic gates pass, time zero/small/large/large/small/zero
in six isolated sequential workers (symmetric positions; not randomized).
One unmeasured pair then four measured pairs per worker, alternating request
order, empty caches every request. Identical retention-capable code in every
cell. Synchronize each whole GPU forward; include reads, verification, H2D,
decode and routing. Score last three decode tokens only (24 latencies per
request per arm); report means/p95 and require >=10% decrease in **both**
for each request and budget vs zero. Separate real cache payload, shared
parameter bytes, active KV, CUDA allocation/reservation peak, host scratch,
process RSS and cgroup memory peak; these are not summed as disjoint parts.
Cold payload does not imply cold hardware. No quality re-promotion, performance
claim against other engines, or inference about larger batches/contexts.

### Separate admission and native-resident control

After the physical byte audit, but before these controls: repeat both
frequency cells on the same fixed histories in separate fresh workers with
a **640 MiB PyTorch CUDA allocator** limit (not a whole-device cap). Require
readback of the fraction, a 1 MiB success and 641 MiB controlled rejection
on an otherwise available GPU; then discard the probe. Compare every
recorded route, tier, byte and logit hash with the unrestricted qualification.
Require measured reserved peak <= cap. Run original fully resident native
BF16 under exactly the same cap; report whether model admission succeeds,
distinguishing an expected CUDA allocator rejection from other failures.
Also measure original native BF16 unrestricted in two fresh workers, each
one warm-up and four measured pairs, same inputs, batch, synchronized clock
and GPU. Require all logit hashes against the original BF16 oracle. Report
its actual memory and wall clock; it is not a cache-matched or
equal-precision comparator. No speed claim from an OOM. No downloads.

## Physical results (WSL2, GPU 0)

Granite-3.1-1B-A400M-Base, full 24 layers, eager deterministic torch
2.7.1+cu126, RTX 4090, driver 610.88, Linux 6.6.87.2-microsoft-standard-WSL2,
guest ext4, 6 GiB host cgroup/no swap. Workers mount only the stripped core,
verified HQRG3201 packet bank, placement metadata and CRC library. No
original experts or oracle arrays are visible in the demand workers.

| GPU/RAM cap and W6 placement | Request 1: file / H2D MiB per step | Request 2: file / H2D MiB per step |
| --- | ---: | ---: |
| 0/0 | 291.00 / 252.00 | 291.00 / 252.00 |
| 58.5/117 MiB, seeded control | 261.27 / 242.95 | 260.67 / 244.51 |
| 58.5/117 MiB, frequency | 225.71 / 223.62 | 226.71 / 226.93 |
| 117/234 MiB, seeded control | 231.13 / 236.16 | 228.12 / 237.55 |
| 117/234 MiB, frequency | 193.57 / 207.78 | 191.96 / 210.56 |

Each row includes both cold first touches and all seven positions per
request. In each of five cells, every logit hash (688,128 scores), route,
depth, and 5,376 projection fetches matched the independent audit. GPU
hits required no base H2D; RAM hits required no base file read. Both
learned placements beat both controls for both requests. File bytes are
verified O_DIRECT transfers, not host NAND writes/reads. The process-wide
Linux read counter agreed exactly for nine of ten qualification histories;
it included an additional 36 KiB in the remaining one. The separate transfer
counter measures actual uint8 tensors uploaded, not PCIe bus transactions.

Within each qualification worker the observed CUDA allocation/reservation
peaks were 375.00/400.00 MiB (zero), 432.16/470.00 MiB (small frequency)
and 488.63/542.00 MiB (large frequency). Shared BF16 parameters were
241.60 MiB, seven-position active KV 0.328125 MiB, usable host read and
compact staging 8.844 MiB. The actual compact GPU/RAM slot occupancy was
57.28/114.56 and 56.06/112.12 MiB at small capacity, 114.56/218.16 and
112.12/213.28 MiB at large capacity on the two requests. Never add these
to allocated/reserved as independent quantities. Process RSS and cgroup
peaks are recorded per worker separately; they count different resources.
Do not assume the 64-step training-trace forecast is the 7-step physical
result. Cache residency never changes the earlier quality decision.

### Latency and admission

All 336 measured forwards and 84 warm-up forwards reproduced the
independently qualified witnesses across the six periods. Every measured
request's total kernel read counter matched the authenticated file bill.
Only the three post-prompt intervals per request are used in the clock:

| Physical placement | Request 1 mean / p95 ms | Request 2 mean / p95 ms | Mean decrease vs zero |
| --- | ---: | ---: | ---: |
| Zero (same new runner) | 849.28 / 880.65 | 847.18 / 867.09 | — |
| Small frequency | 570.22 / 633.05 | 576.36 / 616.26 | 32.86% / 31.97% |
| Large frequency | 494.23 / 544.17 | 480.14 / 535.63 | 41.81% / 43.33% |

Small/large p95 decreases: 28.12% / 38.21% on request 1, 28.93% /
38.23% on request 2. All eight registered comparisons passed. For large
placement, the three decode-only steps averaged 160.69 / 151.78 MiB
file and 191.06 / 199.19 MiB H2D on requests 1 / 2. The above zero
control uses the new per-expert copy and batching path; **do not splice**
it with the old zero-retention or all-W8 clocks. These are two short
histories and 24 decode observations per cell, not production p95.

Both frequency placements separately reproduced the complete witnesses
under the enforced **640 MiB PyTorch CUDA allocator** cap. A 641 MiB
allocation was rejected and a 1 MiB control succeeded in each fresh worker.
Reservation peaks were 470 and 542 MiB. Native BF16 model placement raised
CUDA OOM under the same cap. This is not a total card-memory/MIG limit;
driver/runtime allocations outside the allocator are not capped. Latencies
in the table were measured unrestricted, not under the separate cap probe.

With the cap removed, original all-GPU BF16 **was much faster**:
35.59 / 38.66 ms mean/p95 on request 1 and 34.92 / 38.03 ms on request
2. Both native workers matched the independent BF16 scores, with
2.518 GiB maximum CUDA allocation (2,669,250,560 B of parameters).
Thus the result is an admission and memory/latency tradeoff. If the
original model fits, this evidence favors native residency for speed.
A competitive **host-offloading** engine under matched memory is a
separate next baseline; a full-GPU OOM does not establish a win over it.

### Reproduction

Use `freeze_granite_rtn_slots.py` on the sealed B witness, then
`granite_rtn_cache_run.py` once per qualification cell and registered
period in isolated workers. Run `granite_rtn_cap_run.py` separately for
the two capped placements, capped original load and two uncapped native
workers. For the CPU audits use `audit_granite_rtn_cache.py ROOT PIN...`
(5 then 11 ordered result pins), `audit_granite_rtn_cap.py ROOT/cap PIN...`
(7 pins). [Ordered receipt list](evidence/granite-rtn-cache.sha256).
Evidence root on WSL: `progressive-1/rtn-cache-v1`. Mac and WSL
independently produced three byte-identical JSON reports:
qualification `eed1561d851a28db71074fb91d7203a98becceafd132030d48ca465b756b7342`,
clock `4848667aee154a063a521950157f128396e79b128e8bd5edd47e38cc7f327c06`,
cap/native `64aa3c855e0757d54373d2a75151598cda47429223d935e879d9fb18c13d6f75`.

### Conventional offload baseline: vocabulary preflight only

No downloads. The existing llama.cpp checkout at
`4762ad7316dcdec20016ab5985fb46a27902204d` registers Granite MoE.
Its unmodified converter, with the local `convert-deps` directory and
`--vocab-only --outtype bf16`, exported **zero model tensors**. Using the
existing compiled libllama and a C++17 CPU-only vocabulary probe (system
g++ 15.2), all 8,385 IDs on 138 strings agreed with the publisher HF
tokenizer, with no implicit BOS or special-token parsing. Of the 128
development windows decoded back to text, 125 re-encoded to the original
window IDs; both engines agreed even on the three noncanonical boundaries.
For scores always pass the original sealed integer IDs, not re-encoded text.
Witness: `progressive-1/external-granite-v1/proof.json`;
`granite_vocab_probe.cpp` and `check_granite_vocab.py`. The earlier Mistral
scorer's hardcoded 32,000-way head must **not** score this 49,152-way model.
No claim yet about llama.cpp model weights, numerical parity, partial GPU
offload or speed on Granite.
