# One immutable encoder block retained across translations

Registered before running the candidate. Compare against the **qualified
three selective RAM slots**, not the weaker zero-cache baseline:
[physical parent](evidence/marian-encoder-host.sha256). Same trained FP32
encoder, dynamic W4/W6 decoder, 256 source-only WMT segments in canonical
order from a cold start, batch 1, active KV on GPU. No new assets.

On first demand only, admit encoder block 1 to a private device allocation.
Blocks 0/2/4 still enter three pinned host slots on demand, 3/5 only pass
through pinned staging. Keep one temporary GPU block for the five other
layers; release it before target decoding. First source still reads and
uploads six frames. Each subsequent source should read two (3 and 5)
and upload five (all except 1). The retained device payload must be
distinct from the scratch slot and stay live during decode; charge its
actual allocation and report peak allocated and reserved. Warm GPU hits
reuse the same immutable device tensor, not a hidden reload or another
host checksum pass; authenticate every host-sourced frame before copying.

Use one fresh isolated WSL2 RTX 4090 GPU-0 worker, enforced 336 MiB
native PyTorch allocator, 4 GiB no-swap cgroup and unchanged thin core.
Require all 256 complete reference row hashes (including hidden,
full logits, token IDs, stops and ordered decoder packets), exactly
516 encoder reads and 1,281 uploads versus 771 / 1,536, same host arena
and decoder traffic, zero encoder accesses during decode. Both additional
capacity *used* and an allocator rejection are results: no increasing the
cap, changing precision or substituting a reduced panel. This is a
feasibility/traffic experiment, not a first-token speed measurement.

### Conditional lower-budget test

If and only if the 336 MiB full-score and traffic gate passes, run two
fresh **320 MiB** allocator workers: selective host slots only, then the
same host slots plus retained GPU block 1. This cap is 6 MiB above the
host-only parent's measured 314 MiB reservation but less than an extra
12.03 MiB block plus that reservation. The allocator can reorganize its
segments; arithmetic is not an admission decision. Same cold 256-source
panel, input order, isolation and reference. For completion require all
sources/score hashes and the identical per-arm traffic bill as at 336;
for a denial require a real model allocation OOM after successful cap
probes and reconcile every completed prefix against reference. No
fallback within a measurement or relaxing the cap. Report all four
combinations; recommend a cap-specific placement only if the pair
supports it. Do not infer latency from either limit.
