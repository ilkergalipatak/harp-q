# Mistral W2 up: place the dot, do not discard the group

**Decision: test the component before changing serving.** Moving 16 of
112 up groups to CPU preserves their mathematical contribution. Placing
them by physical address avoids most fragmentation. But the isolated
PCIe copy-time difference is only 2.66 ms per 32 layers under a simple
serial model. Neither end-to-end latency nor full-model quality for this
split has been measured. This is separate from the [failed zeroing
experiment](MISTRAL_COLD_UP.md); its physical I/O replay is still pending.

## Evidence from the current Mistral routes

Keep all 20 purchased W4 groups and their W2 ancestors on GPU. Compute
16 **unpaid W2** groups on CPU from their original packed RAM bytes; leave
the other 96 groups on GPU. No weight disappears. Because this is exact
placement, we need not choose the groups with the lowest gate energy.
Taking from either end of the matrix first costs no *extra* GPU range.
Each interior gap used adds one range, so fill the longest remaining
gaps first. An exhaustive eight-group test checks optimality against
every feasible partition, purchase set of size three and transfer count.

Offline replay of two previously measured, SHA-pinned GPU 0 route panels,
64 windows × 64 positions × 32 layers each. The policy sees only the 20
current purchases. No fitting, fresh language evaluation or measured DMA
calls. Counts are contiguous *source weight ranges*, not CPU-output ranges:

| Across all 32 layers, per input position | Panel A mean / p95 | Panel C mean / p95 |
|---|---:|---:|
| Stock, all W2 groups on GPU | 32 / 32 | 32 / 32 |
| Exact split, first 16 unpaid by increasing ID | 211.74 / 238 | 210.86 / 238 |
| Exact split, minimum GPU ranges | 38.67 / 47 | 38.81 / 48 |

Over 262,144 decisions all paid parents remained on GPU; no layer needed
more than three GPU ranges. For the one complete gate rank saved at
window 0 position 16 in each panel, moving the *lowest*-ranked 16 would
leave 355 / 364 ranges per token; by address, 40 / 43. The full-rank
comparison is only two positions, not a population latency measurement.

## Correctness of the host operation

`native/src/v4_host_up.cpp` is a standalone C++17 research operator,
not enabled in the runtime. It consumes selected authenticated W2 bodies
in physical order, scales and four-value codes directly, and follows the
FMA/warp summation order of `native/src/v4_role.cu`. OpenMP may distribute
rows; it may not change the within-row reduction. This is not the older
scalar-codec CPU gate kernel.

On the Mac, against independent dense FP64 multiplication of the *same
quantized weights*: 256 real Mistral up tiles from all 32 layers, two
archived real activation vectors per layer, both compact and inserted at
their actual column offsets into otherwise-zero 4,096-wide rows. All
1,024 comparisons passed, worst relative L2 **1.079e−7**. Both layouts'
FP32 outputs were byte-identical in all 512 cases. Full-width, nonzero
seeded tests also exercise nonadjacent groups. These fragment checks do
not establish complete real-stripe CUDA bit parity, language PPL,
WSL host throughput, or that a split can run behind the existing GPU
kernel without a change. A host-computed output must not be overwritten
by a later kernel reading a stale or absent parent.

## New measurement on the Windows machine

WSL2 6.6.87.2, RTX 4090 physical GPU 0, SM89, host driver 610.88,
CUDA runtime 12.9, two idle admission samples. Used the **already installed**
`harpq_h2d_benchmark` (binary SHA-256
`91723a13f17dd0dac2c41b91ed723e6ac6c081f7faff5e05a813b534c91ee92f`).
Synthetic registered host memory, GPU 0 UUID mask, one stream, one
contiguous repeated H2D copy. Per process: 16 warm-up, 128 measured
copies, CUDA events, sampled byte verification. No weights, disks, KV,
CPU dots, cgroup memory comparison or model latency in these clocks.
Six trials, all permutations of the three sizes.

| Synthetic payload per layer | Bytes | Median measured copy time × 32 |
|---|---:|---:|
| Stock: 112 W2 bodies | 16,515,072 | 19.763 ms |
| Split: 96 W2 bodies, assuming contiguous submission | 14,155,776 | 16.952 ms |
| FP32 output: 16 × 128 values | 8,192 | 0.151 ms |

Compute the difference **within** each trial: 32 × (stock − split −
output). Median **2.659 ms**, range **2.602–2.685 ms**. This is the
size-only serial copy scenario, **not** a bound on serving time. It
ignores packet staging, segmented transfers, synchronization and
concurrent work. The actual 4 GiB stock profile's up-only CUDA-event
brackets average 26.13 / 25.64 ms per token for parent uploads and
1.51 / 1.50 ms for up kernels on two C rows; these are separately
observed brackets, not additive foreground time.

The 16 groups need **268,435,456 weight FMAs/token**. To earn the entire
2.659 ms solely through serial copy savings would require roughly 101
billion host FMAs/s *including decoding* before charging any integration
overhead. Real overlap can change this decision. Gross avoided weight
H2D is 72 MiB/token; output H2D costs 0.25 MiB. A fresh activation D2H
would add 0.5 MiB. The incumbent warm CPU gate already copies this
activation, but do not credit reuse until tensor identity, content,
stream, layer, position and lifetime have been verified. At 4 GiB all
these parents already live in RAM: **zero warm up-parent storage saving**.
At 2 GiB only layer 0's up parent is resident; the 32-layer warm-host
scenario cannot be credited to that budget.

**Go/no-go for integration:** first compare complete real RAM stripes
with stock CUDA on the target host, requiring relative L2 ≤2e−5,
unchanged W4 purchases and the same down-selected sets on both fixed
probes for all 32 layers. Then clock stock vs exact split, paired in both
orders, with ready GPU input and synchronized GPU output, including host
work, all copies and scatter. Require lower mean and p95 in both orders
before changing the full serving path. Keep the incumbent otherwise.
Do not start a new model family or claim progress over Q4 on these clocks.

### Reproduce

- `PYTHONPATH=src python scripts/audit_exact_host_ranges.py REUSE PROFILE NEW.json`.
  Verifies the [route](evidence/mistral-v4-residual-cache.sha256) and
  [profile](evidence/mistral-v4-service-profile.sha256) pins. Report SHA-256
  `43a8ee260723d9186950d9537e37b3024e7a8a8affd051906ee001828e7252df`.
- Build with `c++ -O2 -ffp-contract=off -std=c++17 -shared -fPIC native/src/v4_host_up.cpp -o build/v4-up.so`.
  Run `PYTHONPATH=src python scripts/audit_exact_host_dot.py SAMPLE REUSE build/v4-up.so NEW.json`.
  [Sample pins](evidence/mistral-midpoint-v4.sha256); digest of the FP32
  outputs on the tested build: `5289d48569cad157061f67aa0e7f8ffe09eca56cc97570b636d4463b93883a0a`.
- Private WSL directory `mistral-refinement-regret-v1/exact-up-link.OxAie8`:
  [raw timing ledger](evidence/mistral-exact-up-link.sha256). Each result
  used `harpq_h2d_benchmark --bytes N --warmup 16 --iterations 128 --json`.
  Denote table rows A,B,C: trial order ABC, CBA, BCA, ACB, CAB, BAC.
