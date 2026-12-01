# How much of the expert pack is actually seen during one streamed request?

Use the two exact [64-position admissions](GRANITE_FULL64_AHEAD.md), eight
scored requests each, no duplicate prompt, warmup, time comparison, new
GPU work or assets. Register before inspecting coverage. At 1, 4, 16, 32
and 64 processed positions, per request count distinct (layer,expert)
prefixes and distinct W8 tails. Denominator: 768 expert identities, or
the 768 complete paired expert files' aligned size, **not** the whole
model, shared tensors or KV. Distinguish (i) which experts were ever
needed, (ii) how many unique expert-file bytes were read, and (iii) the
actual cumulative guest file bill, including repeated reads. Never sum
unique ranges across different cold requests as if they shared a cache.

Independently reconstruct the union from the observed serial tight and
wide per-expert range bills (full W6, full W8, or W8 tail of a resident
W6). Require agreement with the ordered route/depth union at every
position, not just the checkpoints, and exact original per-budget total
file bytes. Report means and per-request ranges; full-horizon repeat
factor is total billed bytes over total within-request unique bytes.
Touching most of the pack over time is different from allocating the
whole pack at once. Guest O_DIRECT requests do not prove NAND reads.
