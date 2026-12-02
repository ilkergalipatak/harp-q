# Mistral: same-history external quality and decode cost

Development falsification, not publication confirmation. Freeze HARP's
existing early down-rank schedule, learned parent table, healthy selected
upper bands, no KV replay and no late-stage omission. Compare against the
previous primary conventional control (b6000 llama.cpp, Q4_K_M, last
14/33 layers offloaded). No new model or text. Use PROMPT_DEV rows 0 and
32, never select a row by its outcome. Each worker receives 64 input IDs;
the 65th is visible only to the auditor. Each scope scores 16 prefill
positions then 48 single-token forwards on a common real history.

Counterbalance the fresh cells: row 0: 2Q, 2H, 4H, 4Q; row 32: 4Q, 4H,
2H, 2Q (Q = external, H = HARP). Both engines serve batch one, GPU 0,
WSL ext4, 2 or 4 GiB cgroup maximum and zero swap. Cold-check the
private GGUF's guest pages before each Q launch so a prior process's
already charged cache cannot subsidize mmap. H uses direct weight
reads, its existing allocator cap and the known per-tier residency
plan. Do not call these identical *total VRAM* limits: the HARP cap is
on its allocator, while llama.cpp uses explicit offload placement.

Record complete logits. Across budgets require exact scores per engine
and per row; H must also match the previously sealed dev-learned logits
and up/down choices at all positions. Reprice its packet receipts.
Score the 48 targets following the 48 width-one inputs (ID positions
17..64, zero based). Primary clocks: the last 46 of those forwards,
host-observed input-ready to CPU-accessible logits, excluding audit and
output-file serialization. Report mean and linear p95; no TTFT,
free-generation latency or page-cache/NAND inference. A development-panel
screen can advance only if H has at most +1% PPL and lower mean and
p95 on **every row and budget**. These two familiar windows cannot
establish an interval over documents. A failure is retained, not tuned
away on these inputs. No reserve/WMT release or model download.

**Separate resource sensitivity, fixed before running it.** The primary
Q/H comparison cannot certify a common total GPU cap. The first live
2-GiB board samples showed the primary Q process consuming more GPU
memory. Reuse the published 10-layer offload control (T) from
[the earlier layer-placement experiment](MISTRAL_K_LAYER_BUDGET.md);
no offload search. After the complete primary sequence, run T on row
32 at 2 then 4 GiB, then row 0 at 4 then 2 GiB. For each original H/T
pair report sampled board peaks, NLL, mean and p95. If T's observed
peak is no greater than H's in every pair it tests a *smaller sampled*
GPU footprint, not a hard memory fence. Do not replace primary Q by T.

Secondary engineering diagnostic: compare actual H2D bytes of each
healthy H forward, and its mandatory baseline projections alone, to
the theoretical raw upper bound of a one-way Gen4 x16 PCIe link
(32 GB/s even before encoding/packet costs). This gives a necessary
byte reduction for a sustained target time, not a new empirical speedup.
Do not apply it to CPU-resident matmul, peer-device transfers or partly
resident workloads with different receipts.

Separate explanatory replay, not part of the speed gate: 14-layer Q on
row 0 at 4 then 2 GiB, after the primary and sensitivity sequences.
Read Linux `/proc/self/io:read_bytes` immediately before/after each
synchronized forward. Require the full scores to reproduce primary Q
and cold guest pages, same cgroup and placement. Report all 48 decode
deltas (including the first two); compare against the existing H per-step
guest counter. Hypothesis: more RAM suppresses the Q worker's charged
storage reads much more strongly than H's. Use these extra clocks for
no primary timing result. Process I/O is not NAND traffic.

## Primary result: the healthy progressive policy does not beat Q4_K_M

All eight processes finished. Windows/WSL2 6.6.87.2, ext4, NVIDIA
driver 610.88, RTX 4090 GPU 0, PCIe Gen4 x16 at load, PyTorch 2.7.1+cu126,
llama.cpp b6000 (`4762ad7316dcdec20016ab5985fb46a27902204d`), eight CPU
threads for the control. No swap or OOM. On both requests H reproduced
the **whole** earlier learned score/routing archive at 2 and 4 GiB. Each
engine's scores were bit-identical across budgets. The candidate was
unchanged between quality and clock measurements.

| Development row | Host cap | H mean / p95 (ms) | Q mean / p95 (ms) | H relative PPL vs Q |
|---:|---:|---:|---:|---:|
| 0 | 2 GiB | 2114.24 / 2176.18 | 911.07 / 960.82 | +2.380% |
| 32 | 2 GiB | 2154.80 / 2235.13 | 918.05 / 958.28 | −2.961% |
| 0 | 4 GiB | 1530.91 / 1639.42 | 58.16 / 64.62 | +2.380% |
| 32 | 4 GiB | 1547.20 / 1676.00 | 57.37 / 59.99 | −2.961% |

Quality has **96 distinct continuation targets**, not 192: the two
budgets repeat the same text. Clocks use 46 width-one positions per
process; the first two width-one calls are excluded only from timing.
Neither the means nor the p95s favor H. H peaked at 2,124 MiB on the
board sampler vs 2,370 MiB for Q. These are 250 ms samples, not a hard
driver allocation fence. The two engines use different CPU/GPU splits;
the 14-layer control stores KV on both CPU and GPU, H keeps it on GPU.
Do not turn these two windows into population-quality intervals or report
the request's GPU prefill forward as client TTFT.

### Can the last precision packets fix the wide-budget latency?

No, **for this placement and all-GPU projection path**. Each of the 192
physical H decode forwards explicitly moves 4,047,249,408 bytes of
weights plus the embedding row host→device. With twice the host allowance
direct-file charges drop from 3,737,067,520 to 1,957,568,512 per token,
but the H2D charge is unchanged. Even ignoring line coding, packet
overhead and compute, a 16 GT/s × 16 lane one-way link can carry at
most 32 GB/s. One such token therefore takes at least **126.48 ms** of
link service; just matching Q's two wide-budget means would require
avoiding at least **2.186 / 2.211 GB of H2D per token**. This is arithmetic
on verified requests, not a new link bandwidth benchmark.
[NVIDIA RTX 4090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)
and [PCI-SIG Gen4 rate](https://pcisig.com/faq?field_category_value%255B%5D=pci_express_4.0&page=2).

Dropping **all** adaptive up/down tails while preserving the scheduled
parent prefixes and embedding still asks for 3,750,371,328 B (117.20 ms).
Even an unmeasured policy capping every projected parent at W4, with
no adaptive tail and the same matrix residency, needs 3,066,699,776 B
(95.83 ms). W2-only in these same slots costs 1,579,819,008 B (49.37 ms);
being below a clock ceiling proves neither feasible speed nor language
quality. These caps are format-based counterfactuals, **not** generation
experiments. The bound is on this single-request fixed byte stream, not
on CPU-side multiplication, different placement/codecs, batched users,
all quantization, or MoE selected-expert traffic.

### Does extra GPU residency explain the loss? No on these requests.

Four new 10-layer controls peaked at **1,862 MiB sampled**, below H's
2,124 in every pair. Row 0: T's warm mean/p95 was 1083.09/1119.39 ms
(2 GiB), 74.09/91.97 ms (4 GiB). Row 32: 1075.88/1108.85 and
79.92/97.74 ms. H lost both clocks in all four comparisons. H relative
PPL vs T was +3.376% / −2.298% on rows 0 / 32, identical across budgets.
The same Q4 file does not imply identical FP32 logits across CPU/GPU
splits; each control's own cross-budget scores were checked. This is a
secondary, smaller-footprint comparison, not a replacement for primary Q.

### Why is Q so sensitive to the host cap?

Two independent 14-layer I/O replays on row 0 produced the **exact primary
Q score digest** at each cap. The prefill charged 2.450/2.449 GB of
process storage reads. For the following 48 width-one forwards:

| Row 0, per decode step | 2 GiB host | 4 GiB host |
|---|---:|---:|
| Q process read_bytes, mean | 2,436,704,939 B | 112,384 B |
| Q min .. max | 2,432,958,464 .. 2,449,551,360 B | 0 .. 262,144 B |
| Q steps with zero charged read | 0/48 | 26/48 |
| H process read_bytes, each | 3,737,067,520 B | 1,957,568,512 B |

This supports a guest-cache explanation for much of the wide-budget
contrast: Q's mapped CPU weights mostly stop incurring charged reads,
while H's direct-read policy still streams nonresident parents. It does
not attribute every millisecond to storage or measure the SSD controller.
The H `read_bytes` figures here are OS counters, independently consistent
with the request accounting, not a substitution of modeled SSD bytes.

**Decision.** Stop optimizing just the order of these dense upper packets
to compete with this external control. Before running another language
panel, require a layout or compute split with a measured warm per-token
H2D budget below the wide-control time × link ceiling, and a credible
guest-read budget. One testable design is keeping more frequently used
parent weights and their compute on the same tier, sending activations or
selected residuals across PCIe. Charge the resulting CPU compute,
numerical differences and actual disk traffic; do not treat rerouted
bytes as saved latency. Leave the 67-document reserve and WMT closed.

### Reproduction and evidence

WSL root `mistral-external-history-v1`. For a fresh installation follow
`scripts/run_external_history_wsl.sh prepare ROOT STUDY`, then run the
Q/H arms in the registered order above, T in its own order, then
`prepare-io` and I at 4 and 2 GiB. Invoke the script with bash and an
absolute path. The study expects the existing WSL paths, scoped GPU UUID,
project Python, original donors, exact toolchain and fresh directories.
Archive contains score/route arrays, clock/memory/OS witnesses and
model-free manifest/IDs only (no weights). From the raw archive
directory check `sha256sum -c receipts.sha256`, then replay:

```sh
PYTHONPATH="$SRC/src:$SRC/scripts" "$PY" "$SRC/scripts/audit_external_history.py" \
  "$RAW" "$STREAM_DEV_DONOR" "$RAW/model-free/manifest.json" "$RAW/model-free/dev.npy"
```

Four H workers authenticated 347,356 completed native selected-body reads;
no extras are implied for external mmap. [Result and raw-archive
seals](evidence/mistral-external-history-clock.sha256). The Mac verified
all 70 receipt entries and independently produced a byte-identical final
JSON from the transferred arrays. Python suite: 1,578 tests on each
host, 35 explicit skips on Mac and 26 on WSL; no failures. This experiment
used existing development inputs only; no new weights or data were fetched.
