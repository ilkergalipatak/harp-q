# Dense Mistral: do residual reads, authentication or uploads set the clock?

Fixed before timing. Repeat the large-budget, host-down, full Mistral
row/scan experiment on the same two 12-ID texts. Isolated GPU 0, eight CPU
threads, 4 GiB guest cgroup, zero swap, 3264 MiB PyTorch limit. No new
weights, no disabling SHA-256, CRC32C, or the W4-parent checks. Verify all
FP32 logit bits, page rankings, per-token file/transfer counters and pools
against the previous host-down witness.

Questions: How much warm wall time is spent in 32 aligned 14 MiB reads,
gathering the 472 pages/layer, checking their integrity and submitting the
H2D? How long are their copies on the CUDA stream? Is the act of measuring
itself material? Sample original and traced full forwards in reversed
process and panel order. Summarize 4..11 inclusive, mean/p95 and each
order's mean. Do not sum the CUDA interval into CPU wall; it can overlap.
If traced mean or p95 shifts by >10% vs uninstrumented on a panel, treat
the breakdown as indicative there. Never infer device-media latency from
guest read wall time. For any follow-up, require identical scored bytes
and outputs and ≥10% reduction in *both* warm mean and p95 on both texts;
compare uninstrumented clocks and state cold cost separately.
