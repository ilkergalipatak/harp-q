# Native Granite under 384 MiB RAM / 320 MiB engine allocation

First integration gate, set before collecting boundary tensors or native
outputs. No additional models or test panels. Replay all 336 normalized
MoE inputs from the two fixed seven-ID histories through a standalone
C++/CUDA operator. These are real layer inputs, not free generation. Check
the capture against the old full-model vocabulary hashes and ordered routes.
The native worker sees only inputs, router weights, full packet inventory,
and the existing HQRG3201 pack; no expected outputs, routes, BF16 experts,
PyTorch runtime, or original checkpoints. Recompute routing and W8 top two /
W6 other six; ties within the same precision class need not preserve rank.
Zero expert retention for this qualification; one projection at a time.
Keep intermediate activation vectors on GPU. Read O_DIRECT and authenticate
the actual frames, ancestry, CRC32C, SHA-256 and padding before decoding.
Check observed file identities/bytes versus independent expected stage bills.
Require exact expert/precision sets and finite outputs at all 336 boundaries;
report bitwise agreement separately for router, input/output projections,
expert mixture and full rows. Exact mixture and selections are required to
claim unchanged semantics for the fixed traces. Numerical closeness alone
does not admit the whole model. Exercise optional suffix absence, missing
base and corrupt stage independently; do not use failures to change gates.
No serving-speed inference. The next gate adds token embedding, attention,
KV, residuals, final norm and tied head: 14 sequences of 49,152 logits
without injected activations under the same two memory limits.

## Results: exact routed expert operator, not yet a full decoder

WSL2 guest ext4, GPU 0 RTX 4090/SM89, driver 610.88. CUDA 12.9.86
offline build with GCC/G++ 12 and explicit CUDA ON. HF/PyTorch 2.7.1+cu126
reference uses deterministic algorithms. All 14 original full-model
vocabulary hashes and 336 ordered route lists survived hook capture.
All 24 BF16 router matrices matched the publisher tensor digests. Only
the resulting 336×1024 BF16 inputs, router weights and packet inventory
were supplied to the standalone native executable. Its file namespace
contained neither expected answers nor the original experts.

| Outcome on the two fixed 7-ID histories | First tight process | Second tight process |
| --- | ---: | ---: |
| Host cgroup peak / 384 MiB, no swap | 137.14 MiB | 128.05 MiB |
| Engine allocation peak / 320 MiB | 4.61 MiB | 4.61 MiB |
| Ordered top-8 and top-2 W8 choices | 336/336 | 336/336 |
| BF16 mixture values bit-identical | 344,064/344,064 | 344,064/344,064 |
| Guest read bytes during operator loop | 4,271,898,624 | 4,271,898,624 |

The complete two raw result dumps and both I/O traces are byte-identical.
Also exact **at every boundary**, not just the final mixtures: 10,752
router logits, 2,688 gate coefficients, 2,752,512 input projection values,
1,376,256 intermediate activations, and 2,752,512 output projection
values per process. Each ran 5,376 selected projections and opened
17,472 stage files. The guest read counter in these two loops equals the
stage bill. At zero expert retention that is **291 MiB per position
across 24 layers**. No reduction in traffic versus the previous cache
layout is claimed. Kernel read bytes are not physical NAND counters.
Device charge is engine-managed allocations, not total VRAM used by
the driver. Probes run before the measurement and reset the ledger.

**How the native path works.** Compute BF16 router logits on GPU; copy
only eight IDs to host for file selection. Each requested parent chain
goes through a private aligned direct-read buffer; verify the manifest
stage hash and every frame's version, identity, row, width, depth,
ancestry, body digest, CRC32C and zero padding. Upload compact bodies,
expand **one expert projection** into a reusable GPU workspace, multiply,
and discard it. Keep activation, gate and mixture calculations on GPU.
The diagnostic dumps intermediate values *after* their GPU use for
comparison; it does not feed outputs back into this worker.

**What failed and why.** The native cuBLAS control (commit `1e2ce9e`)
still hit host OOM at exactly 384 MiB. In a separate 1,536 MiB diagnostic
it ran, peaking at 648.13 MiB; the first tight attempt produced no rows.
Removing this dependency admitted the custom kernel. Sorting equal router
logits just by ascending ID gets the same eight experts but changes one
top-two upgrade. The implementation now follows the gather/tie comparison
order of the pinned [PyTorch top-k](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/TensorTopK.cpp)
and its [small unstable sort](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/Sort.cu);
two independent synthetic GPU tie controls are checked in every run.
The expert mixture rounds each addition to BF16; summing in FP32 until
the end changed 167,799 of 344,064 outputs on the captured contributions.

The first lightweight kernel matched every route but missed **14 mixture
values** (and 291 down projection values). It is retained as a failed
exactness control. A profiler on synthetic data showed the same 32×4
threads for these 1024- and 512-column products. Cancellation probes on
two separate synthetic seeds (no model weights or reference traces)
distinguished interleaved columns for K=1024 from contiguous groups of
16 for K=512, followed by half-distance lane reductions. Implementing
that order removed all observed differences on the real boundaries.
This is a fixed-shape observation, not a universal cuBLAS contract.

**Prefix and integrity controls.** An independent oracle read the
publisher's actual layer-0 expert-28 tensors, computed group32 scales and
quantization levels directly, and compared both projection types at
W2/W4/W6/W8. All eight GPU results were bit-identical; maximum relative
L2 versus unrounded NumPy double-accumulation results was 0.001775.
A missing W8 suffix returned exactly W6; missing the second stage while
later stages existed returned exactly W2. A missing base and a corrupted
stage each failed without a result. An initial mount-path error prevented
the 12 test processes from launching; only the corrected runs count.

**Next registered integration gate.** Keep these two histories, all
24 layers, exact 688,128 vocabulary values and all ordered routes as the
target. Only integer IDs, authenticated shared weights/metadata, native
code and expert packets may be mounted; no captured activation, route or
expected score. Reset causal GPU KV between requests. Start with zero
retained experts and stream the shared tensor bank in bounded chunks
at admission: 241.60 MiB of shared parameters may fit the GPU once the
117 MiB expert cache is removed, but this estimate is not admission.
Qualify two fresh 384/320 MiB runs, compare the *actual* scores and file
reads, then assess latency separately against a quality-matched external
control. Do not reopen the independent quality panel or claim that the
present operator has generated tokens.

### Reproduce the evidence

Archive: `progressive-1/native-granite-v1`; [hash ledger](evidence/granite-native.sha256).
The opt-in target is `harpq_granite_moe` (Linux x86-64/SSE4.2, libcrypto,
CUDA runtime/driver; no libtorch or cuBLAS on the final path). Configure
with `-DHARPQ_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DCMAKE_CXX_COMPILER=/usr/bin/g++-12`.
After capturing with `granite_native_capture.py`, isolate the operator
from both checkpoints and the capture oracle; use `granite_native_period.py`
in its 384 MiB scope. Short receipts can be replayed without a GPU:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_granite_native.py "$GN" exact1 "$PERIOD1"
python scripts/audit_granite_native.py "$GN" exact2 "$PERIOD2"
python scripts/granite_native_edges.py audit "$GN/edges-mounted" "$PREFIX_ORACLE"
```

All three reports reproduced byte-for-byte on Mac and WSL. No weights,
large scores, credentials or compiler binaries in Git.

## Token-only full decoder: the registered admission gate passed

GPU 0, same WSL2/ext4, driver, CUDA build, fixed IDs and reference as
above. Two sequential **fresh** 384 MiB cgroups, swap disabled, 320 MiB
process-local device allocation guard, batch 1, two histories × seven single-token
forward calls. No timing warmup or latency sample: this is an untimed acceptance
test. The worker reads 14 integer IDs from stdin; no captured activation,
route, expected score, publisher shard or PyTorch runtime is mounted from the study.
The preparation process separately checked all 170 shared tensor ranges against
the publisher-derived index. On admission the worker reads its padded 253,333,504-byte
shared bank via O_DIRECT in chunks ≤1 MiB, checks each chunk SHA against a
pinned digest inventory, and uploads it once. The output head reuses the
embedding allocation. Causal K/V stays on GPU and is cleared at each request
boundary. The 24 layers rank their own experts: W8 for the first two, W6 for
the other six, no expert retention between calls. All quantities below are
per run, not pooled.

| | Run 1 | Run 2 |
| --- | ---: | ---: |
| Host cgroup peak (includes supervisor), MiB | 122.07 | 115.00 |
| Peak tracked engine allocations, MiB | 246.73 | 246.73 |
| Whole 49,152-value vocabulary rows with matching SHA | 14/14 | 14/14 |
| Matching ordered top-8 routes | 336/336 | 336/336 |
| Verified selected expert projections | 5,376 | 5,376 |
| Expert packet file bytes per position | 305,135,616 | 305,135,616 |
| Process kernel read bytes inside decode loop | 4,271,902,720 | 4,271,898,624 |

The complete score, route and per-projection trace files have identical hashes
across the two runs. Guest kernel reads in run 1 exceed expert file bytes by
4 KiB; no claim about physical NAND. The shared bank read at startup is extra
and deliberately excluded from the decode-loop count. Engine allocations
are **not** whole-device VRAM usage: context, driver and other processes
are not charged by this guard. No managed allocation, denied model allocation
or host OOM in either final run.

**Why this was not an automatic pass.** The first token-driven build had
all routes right but only 4/14 matching vocabulary rows. Every shared-layer
boundary matched through the first 12 positions; on the second request,
position 6 (1-based), layer 18 (0-based), one attention probability changed
nine context components. Independent CUDA cancellation probes distinguished
16 interleaved lanes per output-head row from 32 in the expert kernel, and
four 16-term accumulators for Q·K. The revised build reproduced 12/14 rows
in two groups, not 14. At the first divergence Q, K, V, the rounded dot scores,
and the reference-weighted V accumulation were unchanged. Two synthetic six-key
softmax panels exposed 5/8 BF16 mismatches for serial summation, zero with the
short-row XOR reduction on each panel. Only the corrected token-only build
qualified. Intermediate comparisons took place *outside* the native worker.
One Linux idle-guard regression rejected a concurrent experiment; its log was
preserved. The exclusive Linux run passed all 988 tests. Mac: 961 pass, 27
explicit skips; CPU native: 13 pass, 20 platform skips.

**Limits / next decision.** This proves that the full model can execute with
the shared weights resident and only routed expert packets entering from
guest storage. It is exact against the **quantized** oracle on the fixed
histories, not against publisher BF16, not free generation, and not evidence
of speed or long-context quality. The worker currently supports only this
short-history experiment. Keep the independent quality panel closed. Next
test the unmodified llama.cpp b6000 **Q6_K** recipe using the existing BF16
GGUF and development IDs; use the same two-sided equivalence gate as the Q4
study (both paired one-sided 95% upper PPL ratios ≤1.01 on **both** panels).
Report a failure as such; use equal-budget latency language only after
quality and memory admission both pass. Separate startup and warm decode.

**Replay.** Use `prepare_granite_shared.py ASSETS INDEX OUT` separately.
Build opt-in target `harpq_granite_full` with the CUDA flags above, then
run the stdlib supervisor in a new systemd user scope/bwrap namespace per
run (384 MiB RAM, zero swap, only GPU 0). Hide the study tree with tmpfs;
from it bind only the executable, supervisor, CUDA runtime libraries,
`capture/inventory.txt`, the shared bank and pins, and the expert pack
read-only; bind a new output directory writable. No `HARPQ_FULL_DEBUG`:

```sh
python3 granite_native_period.py "$EXE" "$CAPTURE_DIR" "$PACK" "$OUT" "$EXE_SHA" --shared "$SHARED"
# Independent audit outside either worker:
python scripts/audit_granite_full.py "$FULL/final1" "$REFERENCE" "$P1" --pair "$FULL/final2" "$P2"
```

The pair audit reproduced byte-for-byte on Mac and WSL. Archive
`progressive-1/native-granite-v1/full-v1`; [pinned artifacts](evidence/granite-full-native.sha256).
