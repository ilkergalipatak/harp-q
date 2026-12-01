# Directly addressable stage zero: MB1

Freeze before examining mask frequencies. The [zlib wire](MISTRAL_BASE_TRANSPORT.md)
saved bytes but lost the operator clock. MB1 is an experimental **host-to-device
layout** after packet authentication, not a new quantizer or SSD container.
Keep the four stage semantics, all scales, residuals, selected pages and slot
assignments unchanged. No new model, corpus or device.

Encode one matrix at a time. Mode is a four-byte little-endian word: 0 plus
the old base or 1 plus the masked base; prefer raw on a tie. Masked mode keeps
all FP16 scale bytes in stripe order followed by dense sign octets. Divide the
upper magnitude plane into 1,024-weight supergroups, each with four groups
of 32 octets. Each 40-byte descriptor contains a u32 absolute payload offset
(relative to the payload start), four u8 group offsets and four pairs of u32
tag bitplanes. An octet with population 0, 1, 2, or more has tag 0, 1, 2, or
3 and pays respectively 0, 3 (index), 5 (combinatorial pair rank), or 8
(literal) bits. Pack little-endian per group, round each group to bytes,
include one final zero lookahead byte and round the wire to 4 bytes. Two
population counts determine an octet's bit offset, with no history scan.

Read all 224 real stage-zero packets (original, grouped up, MC1 down) from
WSL. Require byte-exact round-trip including scales and all 224 original
compact SHA-256s. Replay both sources and both host caps of the frozen
midpoint run. Charge the entire wire only where the original projection
crossed H2D. **Advance at ≥5% of total warm-step bytes at both caps**; if
not, stop MB1 without a kernel timing or layout search on these weights.
If it passes, use the seven previously fixed nonresident family representatives
and all four prefixes for a fused, no-materialization GPU correctness check.
An operator speed claim additionally needs a fresh matched H2D + projection
clock at the actually active depths, not an isolated copy or a CPU time.

**Byte screen passed.** WSL read and losslessly reconstructed all 224
admitted bases. Each of the 123 warm nonresident matrices used masked
mode. Their 1,577,582,592 input bytes became 1,380,808,840 bytes. With
2,226,135,040 bytes unchanged the step estimate falls from 3,803,717,632
to 3,606,943,880 bytes (−196,773,752; 5.173%). The four source/cap
cells agree. Mac reproduced the WSL summary from the independent ledgers.

GPU operator admission: previous seven representatives (MLP at layer 0;
attention at layer 4), two fresh 2/4-GiB no-swap scopes. Use a fixed
FP32 input per geometry (seed 24166 + input width), batch one.
For each W2/W4/W6/W8 prefix require bit-identical output to the established
CUDA op and numerical agreement with independent float64 accumulation of
the NumPy dequantizer (max row-vector relative L2 ≤1e−5 and
`allclose(rtol=3e-5, atol=5e-5)`). Uniform W6/W8 for grouped up are
operator tests: re-permute the actual original authenticated stage tails
with the frozen grouping map. Separately exercise its actual mixed
W4+selected W6 path from WikiText row 256, position 16, layer 0. Verify
the group base/low and selected direct-read page bodies. Never substitute
uniform up for mixed serving. No dense weight tensor or standalone weight
decode in the MB1 GPU path. Record output digests and cross-cap parity.

**GPU qualification passed.** All 29 conditions per cap (28 uniform and
one actual grouped path) matched the archived CUDA controls bit for bit.
Worst relative L2 against NumPy: 2.019e-7. Mac reproduced the WSL report.

**Freeze before clock:** keep the same seven matrices, fixed FP32 inputs
and active depths from the qualified plan. Measure each original / MB1
pair four times per cap, after one warm-up each. Order R/M, M/R, M/R,
R/M at 2 GiB; reverse at 4 GiB. One stream, preallocated pinned source
and GPU buffers; copy the full active prefix including unchanged tails,
and additionally copy all 472 detached 4-KiB pages for grouped up in
each arm. Inputs and identical slot map already resident. Record CUDA
events for H2D and H2D + projection; check output digest after every arm,
outside timing. Sum across seven matrices within each paired round.
Advance only if combined time is strictly lower in all four rounds
at each cap. No SSD I/O, host encoding, allocation, D2H verification,
KV or whole-token latency in the timed interval. Do not tune on losses.

**Matched clock: stop MB1.** RTX 4090 GPU 0, Windows driver 610.88,
WSL2 6.6.87.2, ext4, CUDA toolkit 12.9 (SM89), Torch 2.7.1+cu126.
The seven actual uploads totalled 150,044,672 B original vs 142,728,856 B
MB1 per round (−4.876%, including detached pages). The 5.173% above is
the modeled *whole-step* reduction, a different denominator.

| Host RAM, swap off | H2D ms, original → MB1 | H2D + projection ms, original → MB1 | Combined wins |
|---|---:|---:|---:|
| 2 GiB | 5.686 → 5.435 | 6.071 → 6.045 | 3/4 |
| 4 GiB | 5.696 → 5.442 | 6.057 → 6.016 | 3/4 |

Each cell is a four-round mean of the sum over seven projections. The
per-round original-minus-MB1 combined differences in microseconds were
+13.408, +65.216, +53.568, −27.552 (2 GiB) and +62.816, −8.160,
+45.888, +60.768 (4 GiB). The post-copy interval grew by ~0.224 /
0.214 ms, absorbing most of ~0.251 / 0.254 ms saved in H2D. All 112
timed outputs matched their qualified digest. This is consistent with a
small mean improvement, not evidence of a consistent speedup; no full
model integration or performance claim for this candidate. The independent
Mac replay matched WSL byte for byte. Reproduce with
`scripts/qualify_mask_project.py` and `scripts/clock_mask_project.py`
(`run` on GPU, `audit` from sealed results and input manifests). Both runs'
[pins](evidence/mistral-mask-base.sha256) are retained.
