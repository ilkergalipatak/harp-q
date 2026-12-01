# Granite: integrated causal attention through position 64

Prerequisite: exact [paired product panels](GRANITE_CONTEXT64_REPAIR.md).
Freeze two unused seeds 620454/620455, four 64-position continuous streams
each, 16 queries, 8 grouped KV heads, width 64. Vary scale and cancellation.
Check each step, not just the last: RoPE queries, newly rotated keys, raw
QK, scaled BF16 then FP32-softmax/BF16 probabilities, and the final AV.
Use the native grouped, time-major KV layout and append keys in order.
Compare raw words including signed zero against eager deterministic CUDA
PyTorch with physically repeated KV heads. Require zero differences both
at positions 1–32 and 33–64 on both seeds. A legacy one-warp/one-element
softmax must fail beyond 32 on the same inputs (sensitivity control).

Diagnostic only: no model weights, SSD traffic, budget, speed or language
claim. Worker and oracle share a process here; this gate complements, does
not replace, isolated product-worker tests. Failure means report the first
diverging boundary and stop before a full-model clock.

## Original result and frozen repair

On RTX 4090, original two seeds matched every context output and every
probability, but **failed** the intermediate-word gate. All early words
matched. Across late keys there were 3 differing rotated query words, 2 key
words and 7 QK scores. Both seeds first diverged at key count 50. Legacy
softmax failed at key count 33 on both. Mac replay recovered WSL JSON exactly.
With a unit basis the same CUDA binary differed on exactly 1/4096 rotation
coefficients: zero-based position 49, frequency index 1, sine BF16 raw
word 15181 vs 15182. CUDA PyTorch direct angle division reproduced that
bit, multiplication by a rounded reciprocal recovered the reference bit.

Fix proposed before generating seeds **620456/620457**: multiply position
by separately rounded reciprocal frequency, no per-position constants.
Keep all five intermediate exactness requirements and the negative control.
Replay the original two references with the same hashes, then run the
same four-stream design on both reserved seeds. For this repeat fill all
future native KV with NaNs and append only the present K and V. Recheck
the entire 4096-coefficient basis. No context-64 full model or speed claim
until a separate real-model admission. Study: `context32-v1/causal64-chain-v1`.
