# Paired parent/middle extents: frozen four-way Mistral clock

Hypothesis: adjacent groups of eight parent and eight middle stripes let
one aligned vectored read replace two without changing quantization. The
terminal stream remains separate. Do not disable CRC32C, SHA-256 or the
ancestor checks. A parent-only request must not fetch a child. Preserve
two separate H2D copies, the FP32 expansion kernel and 210 MiB GPU cache.
Use only the WSL-local weights and calibration A; no fresh quality data.

Build one derived 1,596 MiB file. Check both source digests and recover
them by splitting the new file. Verify all 64 paired GPU matrices against
the independently sealed resident oracle, and validate a real parent-only
direct read and orphan rejection. Cold cache admission still does separate
parent, middle and terminal reads (1,008 MiB, 672 calls) and closes the
terminal FD. Warm HARP: 1,596 MiB, 448 calls paired vs 896 separate.

Same WSL GPU 0, 4 GiB no-swap host / 16 GiB device allocator bounds,
same 227 common tensors and GPU KV as the [single-pass trial](MISTRAL_EQUAL_CACHE_CLOCK.md).
Use **fresh scopes for every arm**, not the historical clocks. Order:
paired, separate, Q4, SQ3; reverse for block two. Warm row 4, measured
A rows 0–1 then 2–3; 16-token prefill + 8 teacher-forced decode steps
each. Check output against its own reference, and require identical
HARP top-1 and numeric score witnesses for both layouts at every step.
Decision vs each named control: >5% lower median decode, non-worse p95
and ready TTFT, at least three of four lower prompt medians. Report
startup separately and all three comparisons. Correlated small panel;
no family-wide or publication claim.

## Stronger falsification control (registered before opening the timings)

Even a win here would not isolate the value of *progressivity*. On this
fixed schedule a static mixed model can store native Q4 on the 16 even
layers and the exact frozen learned-middle representation on the 16 odd
layers. Its gate/up payload is `(2,016 + 1,596)/2 = 1,806 MiB`; at 210
MiB of packed cache its ideal recurring payload is **also 1,596 MiB**.
This is accounting, **not a measured latency**. Test it as an exact-quality
control before claiming that the progressive format itself is responsible
for a win. Require all 64 matrices and per-step logits to match; no tuning
on the independent language panel. When evaluating a subsequent *changing*
budget, let that control evict/prefetch too and charge equivalent transitions.
Static fallback at another precision is not automatically impossible.

## Reproduction

Use the [equal-cache WSL environment](MISTRAL_EQUAL_CACHE_CLOCK.md), including
the pinned single-pass GPU kernel. Make a new private `EQ` directory on
the same ext4 volume and link the prior `four.pack`, `four.idx`, `four.json`
into it. Do not snapshot or duplicate all model weights. In separate 4 GiB
no-swap scopes on physical GPU 0 run `scripts/clock_paired_extents.py pack`
then `identity`; then `run ARM BLOCK` in the order above (CLI arm names:
`paired`, `resident`, `four`, `three`). Run `audit` after all eight processes.
The tracked Python/Triton code is the replay implementation. The original
WSL experiment reuses the installed graph and kernel; its private workers
and receipts are identified by hashes. An initial run failed to serialize
a NumPy scalar; its partial JSON was archived and is excluded. All eight
timing scopes were started fresh with score scalars converted explicitly
before exclusive receipt creation.
