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

## Live result: exact from the first call

WSL2 physical RTX 4090 GPU 0, four new processes, four existing
16-token prompts, nine greedy predictions per prompt. **40/40 target
projection calls** read exactly 31,338,496 B each (129 actual guest
O_DIRECT reads/call). Zero target cache hits, zero retained target
weight bytes. Each call still rebuilt and transferred 33,030,144 B
of packed weights to GPU. Scope: one layer-16 FFN down matrix, not
the total model. All 36 step score vectors and complete KV digests,
as well as the local inputs and outputs, matched the earlier full
8+8 split graph bit for bit. All four token continuations also matched
stock. This removes the *cold approximation*, not the split-GEMM
rounding difference vs an unsplit stock prefill.

Per history the target read 313,384,960 B (120 KiB less than the
previous 848 KiB-retention warm arm). Target H2D was unchanged at
330,301,440 B. Sampled board peak 2538 MiB; memory.high events by
history: 1725, 1192, 825, 446. **No timing claim or external-baseline
promotion.** The stock target can instead occupy a larger 31.5 MiB
RAM slot and be fetched only once. Neither mode is a free speedup.
WSL leaves `anchor-parent.ICuSHQ` and `anchor-exact.Bd0jXt`;
[evidence](evidence/mistral-anchor-parent.sha256). In the original
exact-run environment, `"$py" audit_anchor_exact.py | cmp - report.json`.
Next: [unchanged encoder across other down projections](MISTRAL_ANCHOR_LAYER_PRICE.md).
