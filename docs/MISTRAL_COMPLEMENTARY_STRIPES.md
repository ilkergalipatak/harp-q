# Complementary precision in a Mistral gate/up stripe

Register before fitting. Existing Mistral-7B-v0.1 on WSL GPU 0; no downloads.
Consider matched contiguous groups of 128 logical intermediate rows. In each
group exactly one projection uses its original native Q4_K and the other the
previously measured flat-importance Q2_K. This is an experiment on packed
endpoints, not a change to the released four-stage 128×128 format.

On the original BF16 teacher's MLP inputs, compare the two SwiGLU products
to SiLU(gate_F16) × up_F16 using FP32 dots and FP64 squared-error sums.
Fit each binary choice on the first 16 × 64 calibration positions, ties to
Q2-up. Freeze before checking the remaining 16 × 64 positions. Baselines:
all Q2-up, all Q2-gate, and the fitted mask rolled by 56 groups in each
layer (same counts). For a favorable local screen require ≥1% less held
pooled product SSE than **each** baseline. Never infer language from SSE.
If it passes, score frozen full graphs against the same-math static arms
and independent native Q4 on A. Require both halves and paired upper <0
vs both statics, and both halves and upper ≤+1% vs external Q4. No C/E on
a miss. Do not count a non-progressive tensor substitution as JIT serving.

## What changed at the same weight-payload price

32 × 112 gate/up stripe pairs, 2,048 GGUF blocks per projection per stripe.
Q2_K (84 B/block) stays in the mandatory parent. The higher precision role
stores its Q4_K scales/min and high two bits in the same parent, its low
two bits in a separate child. Missing child: fill both low bits with 01
(an executable approximation, not the exact Q4). Present child: restore
the original Q4 bytes. One placement bit per pair is carried in the fixed
index; no additional deployed calibration table. The private format has
only these two prefixes. It does not change released HARP-Q semantics.

| Actual file, FFN gate + up only | Logical bytes |
|---|---:|
| Mandatory base (82 × 4 KiB / pair) | 1,203,765,248 |
| Optional low planes (32 × 4 KiB / pair) | 469,762,048 |
| Index (108 B/pair: orientation, CRC32Cs, digests and parent identity) | 387,072 |
| Manifest | 551 |
| **Total** | **1,673,914,919** |

Guest ext4 allocated 1,673,928,704 B (`st_blocks × 512` for four files).
Offsets are implicit in fixed geometry and ordered layer/stripe coordinates.
Verify the trusted manifest and index before decoding records. All 3,584
pairs were reopened, both CRC32Cs, SHA-256s and ancestry checked, all
completed Q2 and Q4 tensor bytes compared with the independent source
GGUF. Also checked a base-only block for finite vendor dequantization in
every stripe. The full-logit study below uses **all children**; it neither
measures serving traffic nor demonstrates quality with missing children.

## Local error improves and the effect partly transfers to language

WSL2 on Windows, guest ext4 VHD, physical RTX 4090 GPU 0, driver 610.88;
Mistral-7B-v0.1, PyTorch 2.7.1+cu126, isolated 4 GiB host cgroups, no
swap. Original BF16 parameter hashes checked; the 32 captures use actual
post-attention-normalized inputs across 32 × 64 positions. Capture of
the BF16 teacher itself uses its full weights on GPU; it is not HARP serving.
The choice bit was written and sealed **before** calculating second-half
error. Each of the four GGUF sources (F16, Q4, flat-up and flat-gate) was checked against the
previously pinned model identities. Per layer, three real rows of each
Q2/Q4 decode were also checked against the independent vendor decoder.

| Held 1,024 positions | SwiGLU product SSE, summed across layers ↓ |
|---|---:|
| All Q2-gate / Q4-up | 905,849 |
| All Q4-gate / Q2-up | 760,470 |
| Fitted counts, choices rolled 56 groups | 744,753 |
| **Fitted stripe choices** | **674,778** |
| Hindsight best of those two choices per stripe (not actionable) | 673,071 |

The fitted allocation selects Q2-gate in 3,273/3,584 stripes, but only in
23/112 and 3/112 in the last two layers. It wins by 11.27% vs the better
static arm and 9.40% vs shifted placement. On 3,488 stripes the fit-half
choice remains the better choice on the held half; adapting to the held
answers would recover only another 0.253% **on this error metric**.

Separate full-model test on development A, 64 histories × 48 suffix
targets. Eager FP32, no TF32, no KV cache, label-blind worker; each arm
propagates its own activations. The selected arm uses endpoints obtained
by reading back the split bank, not BF16 or teacher outputs. Expanded
per-layer weights are temporary. The unchanged eager Q4 predictions
replayed the archived complete endpoint byte-for-byte. The external
llama.cpp Q4 reference and the eager Q4 are not identical.

| Full-model A control | PPL ↓ | Selected vs control | One-sided upper 95% |
|---|---:|---:|---:|
| All Q2-gate / Q4-up, eager | 12.02260 | −1.497% | −0.860% |
| All Q4-gate / Q2-up, eager | 11.92903 | −0.724% | +0.321% |
| **Selected pairs, eager** | **11.84262** | — | — |
| Original Q4_K_M, eager | 11.66360 | +1.535% | +2.545% |
| Original Q4_K_M, external native | 11.68322 | +1.364% | +2.368% |

Bootstrap resamples whole histories (10,000, seed 620476). The selected
arm improves on flat-up in both halves (−0.407%, −1.040%), but its upper
bound includes no gain. Vs external both halves miss +1% (+1.443%,
+1.285%). **No promotion**, C/E run, throughput claim or model family
advance. Study host peak 1,411,346,432 B, CUDA allocator reserved peak
4,674,551,808 B; these are for the four-arm layer-major **quality oracle**,
not a single-request serving budget or comparison. Host capture/fit hit
the 4 GiB limit without OOM; never interpret cgroup reclaim as SSD service.

## Reproduction and next decision

WSL private study: `mistral-refinement-regret-v1/pair-stripe.QIsoyn`.
[SHA-256 ledger](evidence/mistral-complementary-stripes.sha256) binds
raw grids, choices, full score archives, pack files and independent readback.
`scripts/score_pair_stripes.py GGML_BASE Q4_GGUF A_INPUT_IDS` records the
four-arm worker; run under the input-only mount from the study's `eval`
directory in a fresh replica. Use the original packed up/gate GGUF controls
from [the equal-byte experiment](MISTRAL_Q2_UP_IMPORTANCE.md). On the
original Mac the model-free archive, with neither model weights nor token
text, is available for an independent audit:

```sh
PYTHONPATH=src python scripts/audit_pair_stripes.py build/pair-stripe-proof-v1
```

The open question is the restriction **one high role in every pair**.
Test a zero-sum alternative: allow both roles low in insensitive pairs
and both high in sensitive ones, keeping the number of high planes per
layer and the total serialized budget fixed. Use a separate frozen fit,
the same held controls and measured index/plane prices. Do not infer
that relaxing the restriction will improve language from the current SSE.
