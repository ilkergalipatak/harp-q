# Cold full endpoint: change the parent stream, keep the child information

After the [child-only veto](MISTRAL_ANCHOR_COLD_PRICE.md), test one
predefined lossless parent representation on the same matrix. Keep
the 64 chunk pairs, integrity and alignment, separate usable base,
exact Q4_K endpoint, and total 30 MiB first-call ceiling. Encode the
16 metadata bytes per superblock losslessly (transposed bytes, zlib
level 6). Encode the high two bits per weight with the same byte-rANS
coder, conditioned on four bins of the quantized zero point inferred
from that group's already transmitted scale, minimum and block factors.
Bin edges 6.5, 7.5, 8.5; zero scale uses bin 1. The low-plane entropy
payload is copied unchanged from the validated child-only study; rebind
its dependency to the new parent. No prompts, parameter search or
held-out data. Charge both aligned packs and the actual padded index.

Require (1) a parent-only reopen without any child file, matching the
old coarse wire digest; (2) a separate full reopen using only the new
files, matching both previously pinned original raw and FP32 digests;
(3) contiguous offsets, canonical zero padding, pinned per-frame
hashes and exact EOF. Only a passing size gate can progress to direct
reads and a future GPU graph. Do not infer speed from compressed bytes.

## Size gate and live verification registration

Both offline reopens passed, twice: 16,646,144 B parents, 14,680,064 B
children, 12,288 B padded index = **31,338,496 B** cold; 118,784 B below
30 MiB. The old and new coarse endpoints match; full restores both the
original 33,030,144 packed bytes and the FP32 tensor. This admits only
this new layout. No hardware throughput conclusion.

Next run the four existing greedy prompts, batch 1, GPU 0. Keep the
prior framed-full 8+8/1 GEMMs, GPU stream, host/board budgets and
diagnostics, but use zero retained target packets; direct-read the
padded index + 64 parent/child pairs on **all ten calls**. Fail before
any over-budget read. Check the actually reconstructed bytes each call,
and require bit-identical per-step target inputs, outputs, logits and KV
digests vs the pinned earlier framed-full greedy graph. Only the hashes
of the previous scores/KV are available to the worker. Run four fresh
model processes. Report resource vetoes and fixed 33,030,144 B weight
H2D/call explicitly. No time comparison; no new prompts or weights.
