# Recoverable Q4 for both Mistral gate/up roles

Prospective GPU-0 development gate, before packing or scoring. Keep the
original Q4_K_M model for non-gate/up tensors. For each of 32 × 112 pairs
store both roles' native scales and high digits in an executable parent,
both low digits in an optional child. Verify the two ordered bank SHA-256s
from the previous price preflight, then verify per-packet CRC32C, SHA-256,
and parent identity on demand. Price all real files, including index and
calibration metadata. This private two-prefix study is not the release format.

- At pack time, estimate the mean low digit (0..3) conditioned on the
  high digit (0..3), separately by layer and role, using original weights
  only. Use 1.5 for an empty bin. Save 256 little-endian FP32 means.
  Missing-child dequantization uses that conditional mean. The arithmetic
  control uses the unconditional midpoint 1.5. Paid pairs always use the
  original Q4 values.
- With the frozen conditional means, rank pairs *per layer* by the SSE of
  coarse vs original Q4 SwiGLU products on the first 16 × 64 previously
  captured calibration positions. Smaller stripe index breaks ties. Buy
  59 pairs on even layers and 60 on odd layers: 1,904 children total.
  Report held SSE on the remaining 16 × 64 positions. Equal-byte fixed
  controls: uniformly spaced indices floor(j*112/quota), and the fitted
  placement rotated 56 stripes. No evaluation text or labels in fitting.
- Language screen: the previous layer-value 64-window panel, 47 observed
  suffix targets per history; odd histories are the primary development
  comparison, **not** an untouched confirmation. First require full packed
  and original same-backend Q4 to match complete compact score archives
  byte for byte (including vocabulary final-position logits). Run each
  fixed policy in its own actual demand read pass. No guest read of unbought
  children, count payload and metadata separately. Test both centroid and
  midpoint for the fitted mask, centroid for stride and shifted, and a
  no-child centroid endpoint. Select only the prespecified fitted-centroid
  arm for the decision.
- Require fitted centroid to beat both equal-byte placements and prior
  same-payload HQZERO01-full (odd-history halves and one-sided upper
  strictly <0); against native external Q4 all three relative PPL numbers
  must be <=+1%. Report midpoint without picking a winner post hoc.
  Bootstrap 10,000 whole histories, seed 620732. No single-token speed,
  total storage parity or publication claim from a quality screen.

### Follow-up diagnostic (after language scoring)

The frozen product-error selection lost to the equally priced stride.
Before computing new downstream statistics, fix this diagnostic: replay the
same three masks, unchanged, on the second teacher-activation half. Measure
(a) squared SwiGLU product error, (b) the sum of individual stripe errors
*after* the actual Q4_K_M down projection, and (c) squared error after
summing the surviving stripe contributions through that projection. The
difference (c) minus (b) includes cross-stripe cancellation/reinforcement.
Do not fit a new mask on this diagnostic or reinterpret it as language NLL.

## Measured result: exact full endpoint, no placement promotion

The emitted parent and child streams exactly reproduce the two ordered
preflight hashes: 1,174,405,120 and 939,524,096 bytes. The 104-byte index
records occupy 372,736 bytes; the 256 FP32 means occupy 1,024 bytes
(range 1.31383–1.66784); the manifest is 587 bytes. The bank is
2,114,303,563 logical bytes, 2,114,318,336 guest-allocated bytes, excluding
the plan. A deployed fixed plan adds 448 B. For a limited pass there
are 499,122,176 B of actual child reads (476 MiB) in addition to the
parents; the all-in logical bill, including one read of the index,
manifest, centers and mask, is **1,673,902,091 B**. This fits the
1,673,914,919 B historical all-in cap. The extra full disk payload remains
420 MiB; the rest of the model and its GGUF admission hash are separate.

The same-backend native Q4 weights and the full packed run produced identical
compact score files and identical SHA-256 over **all 64×64×32,000 FP32
logits**. Raw hash: `058dbdf342228bb2034e7df9a646d5a52c3bb51ba143a1698f40a8da3b2d8c53`.
Do not confuse this exact full endpoint with equivalence to a different math
backend (external llama.cpp), or to the original BF16 model.

| 32 odd development histories, PPL ↓ | PPL |
|---|---:|
| External llama.cpp Q4_K_M | 13.35034 |
| Same-backend original Q4 / complete packets | 13.33945 |
| Only parent (no residual file mounted) | 15.22413 |
| Fitted pairs, conditional means (primary) | 13.97999 |
| Same fitted pairs, midpoint | 13.98383 |
| Equispaced pairs, conditional means | 13.46349 |
| Fitted positions shifted by 56, conditional means | 15.50530 |
| Previous HQZERO01-full, same payload cap | 13.74265 |

Primary vs external: **+4.716%**, upper +6.702%, halves +5.544% and
+3.895%. Primary vs stride: +3.836%, upper +6.035%; vs previous:
+1.727%, upper +3.575%. **Gate failed.** The stride control, not a winner
for this preregistered trial, was +0.848% vs external (upper +2.770%,
halves +0.509%, +1.187%). All limited arms really read their distinct,
correct 1,904 children in independent passes. Shift performed worse even
than base; never assume each optional acquisition improves NLL.

### Diagnosis

An independent C/NumPy decoder used the original unsplit GGUF, not the
bank, socket, TorchScript decoder or GPU scatter. It constructed both
fixed placements directly by source row and recovered the same compact
score file hashes. All 128 per-history losses matched, with no differences
in top-1 IDs or final-position vocabulary logits.

| Held squared error on teacher inputs ↓ | Fitted | Stride | Shift |
|---|---:|---:|---:|
| SwiGLU product, before down projection | 753,382 | 956,735 | 2,450,722 |
| Sum of separately projected group errors | 26,059 | 33,761 | 145,231 |
| Error of their sum through real down matrix | 27,274 | 39,943 | 170,280 |

Even after accounting for cross-group terms, fitted looks **31.7% better**
than stride on this downstream local metric but is worse in the language
model. Merely adding the down matrix to this proxy does not explain the
reversal. It does not prove that cross-layer propagation is the only cause.

WSL2 guest ext4, single RTX 4090 GPU 0, driver 610.88, PyTorch 2.7.1+cu126,
deterministic eager FP32, TF32 off, separate 4 GiB no-swap scopes for each
GPU scorer and reader, no KV cache. This untimed layer-major calibration
loads expanded working projections for a layer; no batch-1 latency,
PCIe bandwidth or physical NAND claim. Nothing promoted to serving.

WSL private directory: `mistral-refinement-regret-v1/recover-q4.Aro0hB`.
Packer, isolated reader, scorer, and fractional GPU math are recorded in
`scripts/{pack_recoverable_pairs,read_recoverable_pairs,score_recoverable_pairs,recoverable_gpu_decode}.py`.
The study's `fraction.pt` is a pinned artifact; validate repeated full
and fractional outputs against the vendor before accepting a rebuilt one.
[Separate role experiment](MISTRAL_SEPARATE_ROLE_READS.md) and
[independent stride protocol](MISTRAL_FIXED_STRIDE_CONFIRMATION.md).
