# A real Mistral projection in the live graph

Development mechanism study, not a timing panel. Use the same 16-token
prompt on archived development row 4 and eight teacher-forced decode
steps, full Mistral-7B-v0.1 model, batch one, GPU 0 on the RTX 4090,
WSL2/ext4, FP32/TF32 off. Host cgroup high/max 1472/1536 MiB, no swap,
sampled board cap 2560 MiB. No model or dataset download.

## Control: deployed Q4_K projection

Route only `model.layers.16.mlp.down_proj` through the [previously
verified sm89 weight expander](MISTRAL_FIRST_CHARGE.md) and a C++ call to
FP32 cuBLAS SGEMM. Borrow the caller's actual CUDA stream, cuBLAS handle,
packed device buffer and existing dense scratch. No synchronous activation
transfer in submit; the live graph still uses Python/Torch elsewhere.
Check that the MLP returns this exact result and that block 17 receives
the tensor emitted by block 16. Reference and two native processes must
match every target activation and projection output, all raw vocabulary
scores and all original per-step KV digests.

## Genuine progressive branch: separate quantization experiment

Use the locally pinned original BF16 checkpoint, not the Q4_K values,
to fit **four ordered signed-int2 residual stages** for the whole
4096 × 14336 matrix. Use the reference least-squares quantizer in
128-row strips, 128 × 128 tiles, group size 128, then the regular
version-2 writer and sealed demand reader. No fitting on the activations.
Compute independent NumPy projections for BF16 and each prefix by
accumulating in FP64 and publishing FP32; all 24 real input rows come
from the verified Q4_K graph. Offline checkpoint hashing, quantization,
reference calculation and pack creation are not inference costs.

First qualify one recorded decode vector at all four prefixes. For the
live experiment freeze the sequence **W2, W4, W6, W8, W6, W4, W2, W4,
W8**. Remove just this matrix from the Q4_K common route. Keep everything
else on the incumbent graph; verify that actual input hashes still agree
at all positions. Compare native GPU results with an independent graph
that injects the precomputed NumPy value for that exact activation and
prefix. Oracle H2D and probe D2H are validation traffic. The native
reader must not read any oracle output as its activation.

No retention in this v2 test: each requested stage has 64 aligned
packets (15 MiB). The 16-row prefill is two eight-row calls (not one
16-row read). Require exactly the requested prefix, no stop/discard,
the corresponding physical read bill, and zero activation H2D/D2H in the
projection ledger. For native inference, check full projection vectors
at rtol=atol=2e-4 versus NumPy at the matching prefix. For propagation,
report full score and KV differences against the **same-prefix** graph
(rtol=atol=0.002; all greedy next IDs agree; keys/values of blocks
0–16 unchanged bitwise). Native repeats must agree byte-for-byte.
Any nonzero memory.high rejects resource/timing admission separately
from numerical validation. Do not treat any result as an end-to-end
quality advantage over Q4_K, native llama.cpp or BF16.

## Fixed-input rate–distortion diagnostic

Before fitting a runtime selector, compute a deliberately optimistic bound
on the same development activations. Independently choose a prefix for each
of the ten actual native calls (two 8-row prefill, eight 1-row decode)
to minimize the sum of squared output errors against the BF16 matrix.
Compare to constant W4 and W6 under their exact zero-cache aligned-read
budgets (300 and 450 MiB). Read weights once per call; count all 24 output
rows. This oracle sees the answers: it is not deployable, a new evaluation
panel, a model-language result, or a measured cache policy. Q4_K is a
descriptive distortion anchor with a different cache layout.

## Observed on GPU 0

The Q4_K bridge matched the original graph bit-for-bit on both fresh
runs: same input and output at the target, same full-vocabulary vector
and full KV digest at each of the nine positions. One 33,030,144 B
target extent read, then eight RAM hits; target weight H2D 297,271,296 B.
Peak sampled board 2538 MiB, host high events 1743/1286/1014
(original/native/native). No timing admission.

For the real four-stage pack, **two independent native runs agreed
bit-for-bit** on projection output, scores, KV digests and packet ledgers.
Against the independent same-prefix graph, max absolute differences were
2.38e-7 (projection), 9.54e-6 (all 288,000 scores) and 5.01e-6 (KV).
All nine greedy IDs agreed; keys and values in layers 0–16 were unchanged
bit-for-bit. The actual downstream graph consumed these results; this is
not an offline reconstruction passed off as inference.

| Target precision | Direct file read per call | Relative projection L2 error vs original BF16 |
|---|---:|---:|
| HARP-Q W2 | 15 MiB | 38.07% |
| HARP-Q W4 | 30 MiB | 19.66% |
| HARP-Q W6 | 45 MiB | 11.66% |
| HARP-Q W8 | 60 MiB | 4.63% |
| Deployed Q4_K | 31.5 MiB on its first miss | 6.95% |

Denominator: BF16 output Frobenius norm on the same 24 real activation
rows of **one matrix**, not perplexity or all-layer quality. The mixed
schedule used 10 native calls, 1472 packets and **345 MiB** of aligned
file reads; 358,773,504 B of weight payload crossed H2D. No target
activation transfer in the native projection API. Diagnostic copies
for comparison are separate. These are reader bytes, not SSD NAND
telemetry. Native and oracle board peaks were 2526 MiB. Host high events
were 1675/1142/772 (oracle/native/native): resource admission failed;
no latency, throughput, or external baseline win follows.

The optimistic fixed-input selector improves W4 from **19.66% to
18.10% at 300 MiB**, and W6 from **11.66% to 9.35% at 450 MiB**.
Even the optimum whole-matrix-prefix assignment under these two caps
does not reach the Q4_K distortion anchor. This rules out fixing this
particular gap by rescheduling the same packets at call granularity on
these inputs. It does not rule out different encodings or allocating
residuals per tile. Next distinguish those two possibilities: test an
offline per-tile allocation on development inputs, charging aligned
packet extents (not fractional tiles), and validate on disjoint
activations before any new timing or cross-model promotion.

### Privacy correction and replay

An initial validation hook accidentally persisted diagnostic copies of
the GPU KV tensors. They were never read by inference. All 27 individual
files (141,557,760 B) were identified by SHA-256/length and unlinked;
other entries were preserved. No secure sector-erasure claim. The
reported progressive result above comes from **three fresh runs with
no KV file output**. The independent observer received diagnostics over
a local abstract Unix socket, kept its 45 MiB reference in anonymous RAM
in a separate swap-disabled cgroup (300 MiB max), then exited; only
digests and error statistics remain. The observer's memory and transfers
are validation overhead, not free runtime capacity.

The [receipt list](evidence/mistral-live-projection.sha256) is relative
to the WSL study directory `elastic-host.6Bw2ZE`. Existing model and
private activation files stay there. With the archived WSL environment
and pinned Python, no download is needed to replay:

```sh
# Starting in elastic-host.6Bw2ZE
export PKG="$PWD/live-residual.KEYsoY" CONTROL="$PWD/projection-abi.chV0ts/reference"
cd live-ram-only.rLUpZI
OPENBLAS_NUM_THREADS=1 "$py" audit_live_prefix.py | cmp - report.json
OPENBLAS_NUM_THREADS=1 "$py" measure_prefix_bound.py | cmp - bound.json
```
