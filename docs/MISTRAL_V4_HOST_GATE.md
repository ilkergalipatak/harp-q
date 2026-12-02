# Mistral V4: compute the packed W4 gate where its weights live?

Single-request placement test, not a model benchmark. Reuse only Mistral
G0 + diagonal T1 and the layer inputs at window 0, position 16 of the
previous transfer-screen BF16-down diagnostic. Its archived post-SiLU
values are an independent dense-matrix oracle for these exact inputs.
Do not open panel E, another model, or the original BF16 weights.

## Decision registered before clocks

Use GPU 0 only. Run in separate 2 and 4 GiB no-swap WSL cgroups. Donate
at most the historical *occupied* host weight pools (369,793,536 and
2,084,683,776 B) to consecutive whole gates: layers 0–10 or 0–31.
The same page-locked original packet bodies serve both arms. No dense
weight copy, host-only expanded lookup table, or GPU weight cache.
Authenticate packets at admission (outside timing). On the GPU path,
copy one whole gate then execute the existing fused B1 CUDA kernel.
On CPU, fetch the GPU activation, project directly from the original
RAM bytes with eight threads, and return the FP32 preactivation to
GPU. Report a prespecified 16-thread sensitivity separately. Both
clocks start with GPU inputs ready and finish with GPU outputs ready;
include synchronization. Warm each path twice; then take 12 paired
passes in balanced CPU/GPU order. Warm RAM service, not cold SSD.

For every served layer, require relative L2 error ≤2e−5 on raw CPU vs
packed CUDA and post-SiLU vs archived output. Promote to integration
only if eight-thread CPU mean **and** nearest-rank p95 are ≥10% lower
than the matched GPU component at both caps and its 32-gate serial
time (mean) alone is below the stricter 51.635 ms whole-token target.
Report directional activation bytes, unserved gates and both paths'
raw times. The missing projections, KV, embedding/head, competing
cache entries, and SSD traffic make a positive result necessary, not
sufficient. A negative does not reject all possible CPU kernels.

## Conditional integration (registered before live timings)

If the component passes, isolate this gate on the existing **W6/30
live Mistral graph**. It has the identical G0+diag T1 gate, but a
different up/down bank and router from V4 (20;60,12,0). Results must not
be combined with V4 PPL. Use the sealed row-0 prompt, 16 serial prompt
positions + 11 self-fed decode forwards, normal GPU-resident KV. Force
the same 11 or 32 gates into occupied RAM slots for both arms; allow
other projections to compete for the remaining cache. Charge both
activation buffers. Both use strict packet verification and cold GPU
admission; only the candidate serves warm RAM gate hits on CPU. At 2 GiB
run GPU then CPU, at 4 GiB CPU then GPU. Compare all logits, emitted IDs,
selected/deep bands, guest read bytes and directional transfers against
the matched control; qualify against the historical row-0 oracle. Use
the established ≤0.005 relative logit L2 and ≤0.03/0.15 mean/max NLL
error, all emitted IDs equal, no changed purchased set/depth. Report all
warm positions; require ≥10% mean and p95 reduction in **both** cells
before a larger replication. One prompt is not publication evidence.

The first integration wave is diagnostic only: the WSL CPU regression
suite overlapped the 2 GiB pair. Before inspecting candidate results,
designate a second wave as primary, reverse the four cells (4-GPU,
4-CPU, 2-CPU, 2-GPU), and run no project tests concurrently on WSL.
Keep both records; do not choose the faster of the two.

## Separate V4 storage decision

Use only the existing healthy coarse V4 physical trace, C window 0
position 16. After the GPU trials, replay its 2,560 optional extents
(422,051,840 B) on guest ext4. No parents, weights on GPU, hashing in
the timing, runtime router or hidden future-text inputs. Authenticate
all individual leaf SHA-256 values from the pinned catalog before
timing. Give the workers all addresses up front and open files before
the clock; this is deliberately friendlier than live two-pass decode.
Four separate 4 GiB no-swap scopes in 1/8/8/1 lane order, each one
warmup + five measurements, O_DIRECT and full guest-byte accounting.
Compare the **fastest observed** sweep, not just the mean, with both
historical 4 GiB whole-token targets. No hardware upper bound or sum
of unrelated clocks is inferred. If even this misses, measure a funded
residual cache's hit bytes and displaced parent reads before building
an exact V4 full-model GPU serving kernel.

## Measured result: keep host gates opt-in; the next constraint is file service

Windows/WSL2 6.6.87.2, guest ext4, RTX 4090 GPU 0, driver 610.88, Gen4
×16, Threadripper PRO 9955WX. B1 CUDA is the pinned SM89 build; the new
AVX-512 host binary used guest GCC 15.2, FP contraction disabled except
explicit dot-product FMA. No download. Width one, FP32 activations;
the on-disk codec, complete model weights and active KV placement were
not changed. Neither file-service times nor host-only clocks below are
claimed as GPU throughput.

| Gate component (mean / nearest-rank p95 ms) | GPU copy + project | CPU project + activation round trip, 8 threads | CPU, 16-thread sensitivity |
|---|---:|---:|---:|
| 11 layers, 2 GiB | 14.51 / 14.80 | 8.76 / 9.50 | 7.98 / 8.65 |
| 32 layers, 4 GiB | 41.94 / 43.01 | 25.54 / 33.29 | 23.12 / 24.62 |

Eight threads passed the component gate. Maximum relative L2 across
32 layers: **1.68e−7** against packed GPU preactivations and **1.19e−6**
after SiLU against the archived dense calculation. The 16-thread CPU
column has its own matched GPU controls (means 14.43 / 41.72 ms).
In a separate serialized breakdown, the 32 weight uploads alone took
39.60 ms; the eight-thread CPU dots took 24.31 ms, D2H including stream
wait 1.46 ms, H2D return 1.66 ms. These are diagnostics, not additive
estimates of full-model latency.

**Full W6/30 graph**, same RAM slots in both arms, same one development
prompt and 11 warm forwards, 12 identical generated tokens. KV remained
on GPU. Every ordered selected/deep band matched at every layer and
position, including prefill. Worst relative logit L2 against the
independent dense oracle ≤4.36e−6; CPU vs matched GPU ≤4.22e−7.

| Host cap | GPU gate, mean / p95 ms | CPU gate, mean / p95 ms | Reduction | Charged guest reads per warm token (both) |
|---|---:|---:|---:|---:|
| 2 GiB | 2969.56 / 2986.11 | 2869.05 / 2901.61 | 3.38% / 2.83% | 2,174,558,208 B |
| 4 GiB | 2000.40 / 2027.42 | 1732.31 / 1746.65 | 13.40% / 13.85% | 422,060,032 B |

Accounted H2D (parents, child payload and slot indices, embedding, and
CPU gate outputs): 2,495,706,112 B in either GPU control. CPU: 2,143,058,432
or 1,469,821,952 B per token. Additional gate-input D2H: 180,224 /
524,288 B. The actual avoided transfer was **352,647,680 / 1,025,884,160 B**
net. No guest-read savings. Same 1,652,555,776 B PyTorch reserved peak
on all four primary runs (not board-wide VRAM); host peaks ≤1.70/3.42 GB.
The diagnostic wave also missed 10% at 2 GiB and exceeded it at 4 GiB;
it was not pooled with the clean wave. **The joint performance gate
failed.** There is no same-run comparison to Q4_K_M and no V4 end-to-end
timing or new language-quality win here.

**True V4 (20;60,12,0) storage replay**, not W6/30. In all 24 sweeps
(including warmups), guest charged bytes equaled 422,051,840 over exactly
2,560 calls. For ten measured sweeps per configuration:

| Parallel readers | Mean / p95 ms | Fastest ms |
|---|---:|---:|
| 1 | 499.06 / 511.09 | 488.11 |
| 8 | 85.79 / 87.82 | **83.68** |

Even with all addresses known and no compulsory reads, the best observed
sweep exceeded the historical **51.64–52.34 ms** entire-token goals.
This is not an SSD limit or a same-history external race. At the best
observed effective 5.04 GB/s, a 51.635 ms scenario can pay for about
260 MB; around **162 MB of the optional 422 MB** would need to avoid disk
even if all other service overlapped. Direction: collect exact per-token
V4 purchased-leaf histories on development text and simulate a RAM/GPU
residual cache that **pays for displaced compulsory parents**. Separate
past-only decisions from an offline future-aware bound and verify the
resulting missed extents with real direct reads before a new full runtime.
Do not promote another model or open the publication panel on this result.

## Reproduction

Use the recorded WSL project root `r`, `d=$r/mistral-refinement-regret-v1`,
and the source tree at `$d/src`. Launch the component in a fresh output
directory `$d/gate-host-s1`. For the live runner the fourth argument is
the host cap and the fifth is a fresh output name; use the orders above.

```sh
bash scripts/run_v4_host_gate_wsl.sh "$r" "$d" "$d/gate-host-s1"
bash scripts/run_live_funded_wsl.sh "$r" "$d" 0 4 clean-host-gate-live-4-gpu gategpu
# Repeat with gatecpu/gategpu and the matching output name in the registered order.
bash scripts/run_v4_optional_sweep_wsl.sh "$r" "$d"
PYTHONPATH=src:scripts python scripts/audit_v4_host_gate.py "$d" \
    --wide "$r/mistral-wide-live-v1" --include-pilot \
    --trace "$r/mistral-split-purchase-v1/split-direct/result.json"
```

[WSL evidence checksums](evidence/mistral-v4-host-gate.sha256).
Raw clocks, routes and logits stay outside Git. Portable audit reproduced
the complete WSL result byte-for-byte on Mac; the Mac supplied no timing.
Final reference suite: 1,689 cases on each host, 36 explicit skips on
Mac and 26 on WSL. The latter was rerun after synchronizing an older
trellis unit test in the guest source mirror; no timing was repeated
or selected because of that test. Guest log `host-gate-tests-synced.log`
SHA-256 `b66ab7549009c0e1fbc02318d6090ddb4c30226def9e76049569f11414f71948`.
