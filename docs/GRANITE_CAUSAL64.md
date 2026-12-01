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

## Result: the repaired chain is exact on both repeat and independent inputs

GPU 0, WSL2 RTX 4090, driver 610.88, native CUDA 12.9/SM89/G++12 and
PyTorch 2.7.1+cu126. Sixteen synthetic, continuous 64-position streams
(four per seed), 1,024 positions total. All **3,686,400** intermediate and
output BF16 words matched. The two old full-reference hashes matched the
pre-repair study; the two held-out references differed from both old and
one another. The full sine/cosine basis matched **4,096 / 4,096**.
The deliberately old softmax diverged at position 33 for all four seeds,
on 99,074 / 99,039 / 99,077 / 98,985 of 99,328 late probability words
respectively, never earlier. No timing, weights or model-level result here.

Initial registration `bb2a731`, initial diagnostic `6e2711c`, repair
registration `dec6ef7`, repaired worker `6e65511`.
Replay `PYTHONPATH=src:scripts python scripts/granite_causal64.py STUDY/panel`
(add `--repair` for `causal64-rot-v1`). Raw-output Mac replay reproduced
both WSL JSON results byte-for-byte. [Checksums](evidence/granite-causal64.sha256).
Separate next test: [24-layer full model under two caps](GRANITE_FULL64.md).
