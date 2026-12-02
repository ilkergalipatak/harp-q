# Symmetric reclaim headroom on GPU 0

Frozen before launch. Repeat the [whole-model pilot](MISTRAL_WHOLE_STREAM.md)
on the same four development histories, without downloading anything or
opening a quality reserve. Both engines get memory.high=1,472 MiB,
memory.max=1,536 MiB, swap.max=0. Check the kernel limits before and
after each worker exits; no tolerance on actual peak. Report the 100 ms
sampled GPU-0 board peak against 2,560 MiB, not as a hardware-enforced cap.

Use the verified packed-vocabulary HARP implementation unmodified, two scopes
(warm row 4, measured 0/1 then 2/3). Native b6000 Q4_K_M, 14 GPU layers,
eight CPU threads, cold private GGUF for each row, physical GPU 0 only.
Use the existing native timing + guest-read instrument; require complete
64-position score files byte-identical to the pinned partial-offload runs.
Only compare matching positions: prefill 16, decode 8, batch one; report
both native periods and HARP median/p95. No model-open or cold-TTFT claim.
Execute HARP block 0, native 0..3, native 3..0, HARP block 1. Record true
per-forward guest bytes for both, not physical NAND bytes. No retries to
qualify a failed budget. Report negative results. No quantizer change.

Second arm under the *same* limits: keep the same GPU placement and
use up to 384 MiB spare host memory on demand for other verified common
extents. Freeze model order before timing: 29 nonoverlapping RAM slots,
400,490,496 B. They start empty on each request. The first forward pays
all original reads; remaining forwards each save 29 reads, not the H2D
copies. Require all original score/KV signatures, exactly 23,234,347,008
guest bytes/request, the same 160/73 common H2D copies on cold/warm
steps, the host/GPU limits and full release. Compare to the contemporary
GPU-cache-only arm: >5% shorter median request, at least 3/4 wins and no
worse p95 decode. With both arms finished, compute observed-token NLL
from the actual sealed scores on the same 36 targets. Descriptive only;
this small timing panel cannot confirm language quality for a journal.

## Replay on the original private WSL evidence

Start from the model/pack/input and CUDA environment in
[the whole-stream pilot](MISTRAL_WHOLE_STREAM.md). `DTH` is its private
study directory, `PK=$DTH/packed-vocab` the pinned original GPU-only
worker, `I` the pinned 64×64 input IDs, `ROOTR` the external control
root, and `EXLIB` its verified library directory. Select physical GPU 0
by UUID. Use an empty private `RC` for a **new** run; do not reuse
partially populated cells. Do not fetch models or drop system-wide caches.

1. Stage `launch_reclaim.py`, `reclaim_scope.py`, `reclaim_trial.py`,
   `run_thin_qfour.py` and the auditor in `RC`. From `RC`, run
   `"$py" -u launch_reclaim.py` with the sealed dependencies on
   `PYTHONPATH`. This uses the original GPU-only worker in `PK`, not
   the new RAM-cache worker. Scope witnesses must survive until child exit.
2. Stage `run_packed_thin.py`, `run_thin_mistral.py`, `thin_packed_graph.py`
   and `host_extents.py` from this change in a private `RC/host`.
   After the primary worker exits, export `RC` and `py`; run
   `bash launch_reclaim_host.sh` in `RC`. Each fresh request resets
   both projection caches. Collection of logits for the loss check is
   **after** the timed interval.
3. Put `RC/host` and `RC` first on the sealed import path. Run
   `"$py" audit_reclaim.py "$RC" "$DTH" "$I"` for the primary and
   the same command with `--host` for the combined result. Keep private
   inputs, scores and full receipts on the host. Check SHA-256 receipts
   before comparing runs.

Both engines use the same token histories. The native timed interval
is its instrumented forward; HARP's also includes argmax and any
budget transition. Their nine-forward sums are **not** end-to-end
request wall time or cold TTFT. The fair cache ablation is the
same-engine HARP comparison. The board sampler runs outside the HARP
scope and inside the native worker scope; the board threshold is the
same, but do not claim identical process accounting or a hard VRAM cap.

## Primary result: native qualifies, and is faster

Full Mistral-7B-v0.1 (32 blocks), private ext4 volume in WSL2
6.6.87.2, one RTX 4090, driver 610.88; HARP uses Torch 2.7.1+cu126,
FP32 arithmetic, TF32 disabled. The common weights are native-derived
Q4_K/Q6_K or F32; this is a hybrid model, not uniform HARP quantization.
On the same four 16+8 histories, the frozen GPU-only HARP control
matched all **54** original score/KV pairs including warmup. Each
native process produced the same complete 64-position score file as
its earlier run; all eight private GGUF cold-page checks passed.

| Same positions, batch 1 | HARP, GPU cache only | Native Q4, forward order | Native Q4, reverse order |
|---|---:|---:|---:|
| Median sum of 9 forwards (s) | 23.408 | 10.596 | 10.610 |
| Decode median (ms) | 2,423.88 | 1,057.93 | 1,059.44 |
| Decode p95 (ms) | 2,939.01 | 1,101.64 | 1,096.25 |
| Mean guest read per decode (B) | 2,809,135,104 | 2,442,921,472 | 2,443,195,904 |
| Peak observed GPU board (MiB) | 2,538 | 2,370 | 2,370 |
| Maximum lifetime cgroup peak (B) | 1,089,593,344 | 1,545,601,024 | 1,545,687,040 |

All 10 scopes stayed at or below the hard 1,610,612,736 B host ceiling
even at worker teardown; no swap, OOM, or maximum-limit events.
Native saw high-watermark reclaim events; HARP saw none. This **new**
comparison qualifies under the registered limits. The previous comparison
without reclaim headroom remains rejected; it was not retroactively
changed. Native was faster at both decode quantiles in both orders.

## RAM cache result: an internal win, not a native win

| Same four requests and GPU placement | HARP GPU only | HARP GPU + RAM |
|---|---:|---:|
| Median sum of 9 timed forwards (s) | 23.408 | **21.431** |
| Median prefill, including first fill (s) | **3.736** | 3.844 |
| Decode median / p95 (ms) | 2,423.88 / 2,939.01 | **2,125.04 / 2,681.60** |
| Guest reads/request (GiB) | 24.623 | **21.639** |
| Mean guest reads/decode (B) | 2,809,135,104 | **2,408,644,608** |
| Maximum lifetime host peak (B) | 1,089,593,344 | 1,494,736,896 |
| Peak observed GPU board (MiB) | 2,538 | 2,538 |

The second tier held 381.94 MiB in spare host RAM; it did **not** get a
larger allowance. Each measured prefill read 160 common projections;
later forwards read only 44 from storage (87 GPU hits, 29 RAM hits)
but still copied 73 to the GPU. This saved exactly **3,203,923,968 B
per request** (12.12%). Charging the slower first fill still yielded
**8.45%** shorter median nine-forward time, four of four wins, and
**8.76%** lower p95 decode. The predeclared internal speed gate passed.
Each arm matched all 54 reference score/KV pairs, including warmups.
All 12 lifetime host and sampled board checks passed; each request
released its caches; only the three approved weight packs were opened.

HARP with RAM read roughly **1.4% fewer guest bytes during decode**
than native in either order, yet needed about **2.125 vs 1.058–1.059 s**
per median token. Including prefill it still read **more** per request:
23.234 vs 21.982–22.005 billion bytes. These counters measure WSL guest
reads, not host physical SSD traffic. Byte reduction alone did not close
the gap. Do not interpret the 4/4 observation as a statistical claim
for other prompts, models or hardware: cache arms were not interleaved.

On the **same four development histories**, the actual 36 next-token
targets gave PPL **19.91482 HARP vs 19.91655 native**, with 32/36
top-1 matches *between engines*. The two HARP caches are bit-identical.
This is an alignment check, not evidence of quality parity or superiority
on held-out text. No reserve opened; no change to the quantizer,
Marian or Granite settings. No new downloads.

**Decision:** keep the two-tier cache as an experimental option. Next
separate direct-read, packet-verification, H2D and GPU expansion/compute
time on the same sealed requests before changing the scheduler. Compare
against the uninstrumented receipts, keep all integrity checks and
report overlap rather than adding concurrent intervals. A speed claim
against native or transfer to another family remains unproven.

[Worker and evidence SHA-256 ledger](evidence/mistral-reclaim.sha256).
Private WSL leaf: `whole-stream.RD2Km8/reclaim.B2OcGD`; rerunning the
auditor reproduced `report.json` byte-for-byte. Only compact measurements
and digests are tracked in Git; no logits or weights.
