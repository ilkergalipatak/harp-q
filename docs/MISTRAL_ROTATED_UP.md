# Block-local orthogonal transform of the purchased up projection

Freeze before packing or seeing scores. Signed Hadamard transforms for
quantization are prior art (context in [vector prefix report](MISTRAL_VECTOR_PREFIX.md));
no invention claim for the transform. Here the transform acts **only on
the input side of up**, inside each contiguous 128 hidden coordinates.
The output-row coactivation map, 128-row optional read extents, ordered
W2→W4 dependency, W4 gate, W6 attention and ordinary down bank remain
unchanged. In exact arithmetic apply the same right-orthogonal map to
the weight row and the normalized FFN input: their dot product is unchanged.
Use natural-order Sylvester H128 / sqrt(128), one frozen 128-sign pattern
per layer (SHA-256 of ASCII `harpq-rot-up-v1:<decimal layer>`, first 16
bytes, low bit first, bit one means positive). No seed selection or fitting.

Build an up-only authenticated overlay from the two existing BF16 shards.
Use the existing Gaussian V4 quantizer and its scale fit in the rotated
basis, at its original W2/W4 packet lengths. Check exact legacy logical
geometry, canonical CPU decode and unquantized dot preservation. Do not
overwrite any model or pack. Diagnostic layer-major oracle may open more
files than a serving path; no runtime or measured-traffic claim from it.

On calibration A compare the rotated, funded 20/60/11/0 path with both
the same-funded ordinary up path and the original 20/60/12/0 path; the
latter two must exactly reproduce the earlier predictions. Charge the
additional 4KiB transform descriptor even if fetched at every layer.
Primary gate: ≥1% lower PPL vs incumbent, both halves lower, paired
one-sided window upper NLL <0, and also upper NLL <0 vs same-funded.
External Q4_K_M upper PPL ≤+1% evaluated separately. No local-SSE
promotion, post-hoc seed or layer selection. On an internal pass require
independent fresh calibration and a physical selected-row GPU replay.
E/publication stay closed; no other model/download.

## Result: equal-price transformed up did not improve language

Converted 32 layers on WSL2 RTX 4090 GPU 0. The independent up overlay
costs 543,162,368 B of parents and 513,802,240 B of optional children
on disk, plus the 4,096 B descriptor (catalog stored separately). Both
full-precision sides of the transform preserved the unquantized sampled
dot to relative L2 ≤3.20e−7; CPU transform vs the real GPU input was
≤2.10e−7. All 64 large files were hashed again on WSL. Both normal
controls reproduced the earlier compact predictions byte-for-byte.

On 3,072 panel-A targets: incumbent 12.02804, same-funded plain 12.02600,
rotated 12.12819, Q4_K_M 11.68322 PPL. Rotated vs incumbent +0.833%
(halves +1.254%, +0.413%; upper +2.010%; 26/64 wins), vs funded
+0.850% (upper +2.029%), vs external +3.809% (upper +5.062%). The
conservative logical cost is 417,595,392 B even buying the descriptor
32 times. No physical/clock promotion. No seed or layer search.
