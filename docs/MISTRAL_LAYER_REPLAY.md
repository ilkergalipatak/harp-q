# Physical teacher scoring in the original online arithmetic shapes

The [one-block scorer](MISTRAL_BLOCK64.md) preserved same-shape dense
quality but not the online WikiText result. For a known history try
interchanging the **layer** and **decode-time** loops, not changing the
attention or projection shapes. Run one real 16-position prefill and
48 single-position updates per original layer. Keep its seven mandatory
compressed prefixes only while that layer is active. Demand-load each
on its first invocation; keep neither decoded matrices nor optional page
unions. Compute every position's selected pages from its actual activation,
with original parent checks, exact direct queue and unchanged CUDA arithmetic.
Keep activations and KV on GPU. An unknown future token cannot be supplied
to this scoring-only schedule.

Freeze before testing: same four original row-zero sources/budgets and
two 4 GiB reversed-suffix controls, in the [block64 order](MISTRAL_BLOCK64.md).
Both originals already have sealed actual online outputs, including the
WikiText failure against dense; **reproducing**, not removing, that
difference is the test. Require all 64 × 32,000 score bits and all 64 × 32
ranked page lists to match the original 16+48 online worker exactly at each
cap. Also check unchanged first-16 bits when only the later inputs change,
and bit equality across caps. No rescoring, clamping, threshold relaxation
or new shard. Report tolerance metrics if exactness fails, not as a pass.

The original cold acquisitions require at most 162,791,424 compressed
payload bytes in any one trained layer. Replace the larger cross-layer
cache, don't add to it. Require 224 mandatory disk acquisitions and
10,752 mandatory GPU hits, no RAM hits, exactly 8,872,001,536 guest file
payload bytes and 8,758,231,040 H2D bytes per 64-position history under
the original 2/4 GiB host caps, no swap, same Torch allocator ceiling.
Reconcile actual per-position, per-layer queue receipts and 64 embedding
reads; parent-visible scope evidence and actual GPU peaks required.
Six rows (53.232 GB of requested payload), no full cohort or speed claim.
This trial runs **after** the separate Marian clock and regression, not
beside it. It does not change online serving or qualify total WSL client VRAM.
