# Granite group32 RTN-anchor: frozen mixed-prefix comparison

Before mixed scores: use only existing development panels A and B (4,096
targets each), natural BF16 routers, deterministic expert reductions,
GPU 0. Compare all W4, W6, W8 with standalone signed group32 RTN4/6/8
and two mixed policies. Both mixed policies refine the input AND output
of exactly two of the eight live experts from W6 to W8. Dynamic uses native
top two; static uses top-two frequencies at each layer under this new W6
on the **other** panel, ties by expert ID. Seal both fits first. Same upper
one-sided 95% four-window block bootstrap (5,000 draws, seed 620414).
On **each** panel require dynamic/static and dynamic/W6 upper ratios <1,
and dynamic/BF16 <=1.01 to open a new held-out mixed quality panel.
Do not alter quota, thresholds or reference decoding after seeing scores.
Record failures individually. No held-out panel for a failed policy.

Separately qualify a versioned experimental disk format and the genuine
selected-only path: 4 KiB frames, verified identity/ancestry/CRC32C/SHA-256,
missing suffix fallback, no legacy reinterpretation. Dense and physical
arms use separate mounts; compare both greedy prompts' complete logits,
ordered routes, actual depths and byte counts. This is not a speed test.
