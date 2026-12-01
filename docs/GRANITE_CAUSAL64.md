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
