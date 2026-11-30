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
