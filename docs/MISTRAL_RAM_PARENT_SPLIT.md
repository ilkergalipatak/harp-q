# Same Mistral candidate: computing RAM-resident parents on their own tier

Prospective full-model development experiment, WSL2 GPU 0 only. Keep the
[frozen learned down/up policy, external control and two 16+48 human
histories](MISTRAL_EXTERNAL_HISTORY_CLOCK.md). Do not open any other text.
The old host-down study used ordinary down coding and another placement;
it cannot certify these adaptive MC1 scores or these two host budgets.

**First check the premise.** In this healthy per-token stream each fixed
parent is requested once. Even if CPU math is free, all existing RAM slots
hit, and activations are free, relocating just the current RAM parents can
remove at most their total payload once per token. Check the same bound
using the *entire available RAM pool* to allow different parent placement
at fixed GPU contents. This is not a bound for another codec, disk-side
work, deliberate prefetch across requests, or a CPU/GPU placement redesign.

**Physical test.** C uses the previously qualified AVX-512 W6/W8 host
dot only for plain gate and attention parents assigned to RAM. No fallback
is invoked for a GPU or disk slot. On cold prefill, execute on GPU as in H,
repack from the authenticated source into the *existing equal-size* host
slot and compare the last actual prompt input on both processors. Require
relative L2 ≤1e−5 and scaled maximum error ≤2e−4 per matrix. Record this
additional cold work. On a warm hit, copy only the FP32 operand D2H and
return the FP32 result H2D. Selected up/down packets are still fetched on
demand and computed on GPU; active KV never leaves it. Do not materialize
expanded weights or carry a second copy of a resident matrix.

Eight fresh 2/4 GiB, no-swap, batch-one scopes, same GPU allowance and
CPU thread settings. Row 0: 4C, 4H, 2H, 2C; row 32: 2C, 2H, 4H, 4C.
H is the unchanged numerical GPU control. Count 48 target losses per row,
last 46 width-one forwards for mean/linear p95. Require H to reproduce its
old raw outputs; C's prefill must match H bitwise. On the live continuation
report every different top-1, up/down selected set and ordering, largest
absolute score error and relative PPL. Record actual direct bytes and
actuation transfers separately; never count the warm avoided weight as
both saved storage and saved PCIe traffic.

This **same-policy internal gate** requires unchanged selected sets and
argmax, all scores within 0.002 + 0.002 × |reference|, relative PPL change
within ±0.1%, and ≥5% lower mean and p95 in each paired row/cap. Differences
in rank ordering are reported separately. A miss does not erase the other
measurements. Against b6000 Q4_K_M retain the existing independent decision
(both texts ≤+1% relative PPL and faster mean and p95 at both caps);
its previously sealed clocks are context, not a new contemporaneous race.

**Separate physical storage control (registered before measuring storage
time).** Take only the full parent stage files that the original warmed
dev-learned worker actually charged to disk. Exclude all adaptive upper
pages and embedding; change neither files nor capacities. Match each
selected file to its authenticated original, grouped-up or MC1 manifest;
check whole-file identity outside the clock. Open O_DIRECT, then read each
file once per sweep, ignoring all checksums, packing, GPU copies, compute,
and routing inside the clock. Use preallocated page-aligned buffers of 2 MiB;
run one and eight concurrent readers in both orders: 4G/1,8; 2G/8,1;
2G/1,8; 4G/8,1. Each client uses one warm-up and five measured sweeps.
Measure observed bytes, short reads, process guest I/O, wall time and
host cgroup. This is intentionally friendlier than inference: files
and offsets are known and open before the clock. It is **not** a physical
NAND counter, a universal throughput ceiling or another model speed test.
Compare both schedules to the sealed Q clocks, separately from the hard
byte floor for *any* assignment of once-per-token mandatory compact
parents across the two fixed pools.

## What has to come from storage?

At batch one the policy requests **224 distinct baseline projections once
per token**. This is dense Mistral; "on demand" means paging the requested
prefix or selected upper bands, not pretending an entire dense FFN layer was
never called. The 224 compact baseline prefixes total 4,798,283,776 bytes,
before any adaptive tail, embedding, KV or scale traffic outside these
prefixes. The actual GPU weight-pool allowance is 1,000 MiB; host weight
pools are 376 or 2,040 MiB, not the full process cgroup limits. Even with
ideal fractional placement, the amounts uncovered by the two weight pools
are **3,355,443,200 / 1,610,612,736 bytes** (2/4 GiB). This is a capacity
bound for this representation and request, not a general impossibility
result for quantization, batching, a different representation or MoE.

| Host cap | Base files | Gate bytes | Up bytes | Down bytes | Actual full parent file bytes/token |
|---:|---:|---:|---:|---:|---:|
| 2 GiB | 223 | 1,436,352,512 | 967,049,216 | 1,036,517,376 | 3,439,919,104 |
| 4 GiB | 108 | 0 | 623,902,720 | 1,036,517,376 | 1,660,420,096 |

The real physical set above comes from sealed step receipts and file
geometry, not by subtracting capacities. No attention parent is in either
disk set; changing where RAM-resident attention runs cannot eliminate a
single one of these reads. The adaptive upper stages and embedding row
are additional, not included twice.

## Result: a repeatable wide-budget gain, no two-budget or external win

Eight fresh full-model workers finished on the single WSL2 RTX 4090
(driver 610.88, kernel 6.6.87.2, ext4, PCIe Gen4 ×16 at load,
PyTorch 2.7.1+cu126; CPU dot: eight OpenMP threads). All 32 layers'
active KV remained on GPU. No swap or OOM; all eight allocator peaks
were 1,640 MiB and sampled board peaks 2,124 MiB. CPU/GPU execution
placement changed; the slot assignment and both weight budgets did not.

| Dev row | Host cap | All-GPU H mean / p95 ms | RAM-dot C mean / p95 ms | Change in mean / p95 | Previously sealed Q4_K_M mean ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 2 GiB | 2123.72 / 2166.54 | 2122.46 / 2190.69 | −0.06% / +1.11% | 911.07 |
| 32 | 2 GiB | 2123.12 / 2177.55 | 2117.74 / 2176.20 | −0.25% / −0.06% | 918.05 |
| 0 | 4 GiB | 1565.93 / 1685.23 | 1324.23 / 1377.40 | −15.43% / −18.27% | 58.16 |
| 32 | 4 GiB | 1539.83 / 1666.13 | 1320.67 / 1372.39 | −14.23% / −17.63% | 57.37 |

**Quality.** H exactly reproduced the sealed scores and route arrays;
C reproduced the full 16-position prefill bit-for-bit. Across four
48-step continuations, zero top-1 or selected up/down **set** changes.
Order did change inside the same sets: row 0 had 0 up / 2 down
layer-position differences; row 32 had 1 / 4, at either budget.
Largest absolute logit difference was 1.89e−5 or less. Relative PPL
change vs H was under 0.000014% everywhere. Against external Q it
remained **+2.380% / −2.961%** by text. These are 96 distinct scored
targets repeated across treatments, not 384 independent observations.

**Traffic and cost.** At 2/4 GiB, respectively, 30/61 matrices per
warm forward moved their computation to CPU. Weight H2D avoided was
360,185,856 / 1,753,874,432 bytes, while actual FP32 operand D2H
was 491,520 / 999,424 and output H2D 360,448 / 2,138,112. H2D of
weights, embedding and returning CPU outputs combined went from
4,047,249,408 to **3,687,424,000 / 2,295,513,088** bytes; total
direct-file requests stayed **3,737,067,520 / 1,957,568,512** bytes.
The measured CPU dots took about 12 / 57 ms per token; the measured
D2H plus stream wait was another 23–24 / 85–87 ms (not pure copy time).
At 4 GiB the prompt's forward including repack and local qualification
took 11.90–11.92 s vs H's 11.29–11.31 s; this is not client TTFT.
Keep C opt-in: HARP's own wide-budget improvement is real on these
histories, but the narrow-budget and external decision rules both fail.

### Physical storage-only result

All eight no-swap direct-read clients completed. Each cell below has
two clients, five timed sweeps per client, one excluded warm-up each.
Linux charged exactly the requested bytes in **all 48 sweeps**, including
warm-up. Each sweep made 1,784 / 864 full-or-tail direct reads at the
tight / wide budget. It fetched neither sparse upper bands nor embeddings.

| Host cap | Readers | Mean ms | p95 ms | Fastest measured ms |
|---:|---:|---:|---:|---:|
| 2 GiB | 1 | 939.86 | 966.46 | 919.66 |
| 2 GiB | 8 | 462.33 | 464.58 | 461.38 |
| 4 GiB | 1 | 433.06 | 465.22 | 404.87 |
| 4 GiB | 8 | 223.46 | 225.11 | 222.89 |

At 4 GiB even the **fastest tested storage-only sweep** took 3.8× the
slower external **whole-token mean** (58.16 ms). This is not a theoretical
SSD limit. At 2 GiB the eight-reader sweep was *shorter* than Q's
911–918 ms: storage alone does not rule out meeting that target. Nor
can isolated CPU, link and storage times be added as if nothing overlaps.

**Next decision.** Do not promote this RAM-only change or spend the
publication reserve on it. A useful next dense candidate must reduce
the mandatory working set, not just reschedule the same 108 files.
As a planning screen, the measured wide eight-reader rate is about
7.43 GB/s. At that rate 57–58 ms buys only about **426–432 MB** even
with zero other work; this is a scenario, not a promise that smaller
reads sustain that rate. The current wide up parents alone occupy
624 MB on disk; down alone occupy 1,037 MB. First screen a genuinely
smaller base representation / joint FFN placement against sealed byte
receipts, then measure its language loss and live clock on development
data before opening a new panel. This dense bound does not transfer
to an MoE, where unselected experts need not be visited.

**Post-hoc geometry check, not another speed or quality result.**
Reprice each mandatory projection with the actual prefix lengths and
re-run the existing whole-matrix slot allocator on both pools; change
no test text. Caps can only remove stages, never add one to a shallower
matrix. The healthy predicted framed bytes exactly reproduce both
physical parent sweeps. At 4 GiB, the following are mandatory file
MB/token (decimal), with both caches already warm:

| What-if prefix cap | Ideal fractional lower bound | Actual placement model |
|---|---:|---:|
| Healthy policy (unchanged) | 1610.6 | 1660.4 |
| Cap every parent at W6 | 1275.1 | 1317.3 |
| Cap the FFN only at W4 | 1082.1 | 1102.1 |
| Cap up/down at W2, leave gate unchanged | 612.4 | 631.8 |
| Cap every parent at W4 | 411.0 | 427.6 |
| Cap all three FFN parents at W2, keep attention unchanged | 0.0 | 0.0 |

Even the all-W4 case almost exhausts the illustrative 426–432 MB
envelope **before** fetching any selective residual, embedding or doing
any math. Only the all-FFN-W2 case **among the alternatives screened**
leaves all mandatory parents resident at 4 GiB; at 2 GiB it still
needs 1,450.6 MB of framed parent files/token. This case is worth a
development-only *quality* falsification with explicitly budgeted
selective refinements, not promotion as a W2 inference mode. No logits,
fully working native W2 path, timings or quality for these hypothetical
policies are implied by geometry. Reproduce with
`scripts/screen_parent_prefixes.py EXT/model-free/manifest.json`.

**Evidence.** The 44 hashed raw files and both WSL summaries replayed on
Mac with identical SHA-256; the separate geometry report also matched
on both hosts. [Digest ledger](evidence/mistral-ram-parent-split.sha256).
Weights, raw logits and traces are not committed.

### Replay

Use the existing two matched development histories and their sealed
external evidence directory (`EXT`). To repeat execution use a new
empty Linux results directory containing the checkout under `src/`
(`OUT`); `R` is the existing WSL experiment root with the authenticated
pack. Never reuse an output cell. GPU host driver/toolchain, shared
buffers and synchronization boundary are those of the linked external
study. No model downloads are required.

```bash
for spec in 0-4C 0-4H 0-2H 0-2C 32-2C 32-2H 32-4H 32-4C; do
  row=${spec%-*}; tag=${spec#*-}
  bash "$OUT/src/scripts/run_external_history_wsl.sh" "${tag:1}" "$R" "$OUT" "$row" "${tag:0:1}" || exit 1
done
```

The storage worker takes `EXT ORIGINAL_PACK MC1_PACK GROUPED_PACK OUTPUT
HOST_GIB LANES`. Run it inside a fresh systemd user scope with
`MemoryMax=${HOST_GIB}G` and `MemorySwapMax=0` each time, in the
order above, naming the eight outputs `storage/b*.json`. Copy the
grouped result and MC1 manifest (metadata only) to `model-free/group.json`
and `model-free/mc1.json` in the output directory. Recheck from raw
evidence on either machine; neither replay reads model weights:

```bash
(cd "$OUT" && sha256sum -c receipts.sha256)  # macOS: shasum -a 256 -c
export PYTHONPATH="$REPO/src:$REPO/scripts"
python "$REPO/scripts/audit_ram_parent_split.py" "$OUT" "$EXT"
python "$REPO/scripts/audit_parent_sweep.py" "$OUT" "$EXT"
```
