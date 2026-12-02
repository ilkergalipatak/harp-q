# W6/30 live decode protocol

Reuse the two sealed 16-token development prompts (rows 0,32); no new data or weights.
Each self-fed worker produces twelve greedy tokens, runs all 32 layers and keeps active KV
on GPU 0. For each up/down pair, rank physically permuted 128-channel groups by live
gate × cheap-up energy. Buy three leaves on ranks 0–29 and one more on ranks 0–1.
Compare against the independent dense expansion on the *worker's* consumed IDs:
all generated tokens must match, maximum relative logit L2 ≤0.005, mean/max absolute
next-token NLL discrepancy ≤0.03/0.15. Count route and depth disagreements separately.

At both 2 and 4 GiB cgroup limits, require a 960-request, 422,051,840-byte optional
read per position in the healthy case. Record guest O_DIRECT accounting, packed H2D,
separate control bytes, allocator peak, warm mean and p95 excluding the 16 prompt positions.
Do not call guest reads physical NAND reads. Historical W6/23 self-fed clocks are
descriptive only; a same-history paired comparison is needed to claim a speed advantage.
No reserve or evaluation data may determine packet placement.

Second, test a verification-only optimization on those exact self-fed requests.
The proposed worker must read and SHA-256 *every newly read leaf*, even on a
repeat. Only if those digests, both parent identities, matrix coordinates and
depth are already proven can it omit reconstructing the inner frames to
recheck their CRC/headers. No weight body may survive in this proof table.
First admissions or increased depth must validate the whole new prefix.
Corruption, changed parent or missing data must not enter the CUDA slab.
Before optimizing, require bit-identical scores, same routes, bytes, and
output IDs against the strict validator. Performance target: at least 10%
lower warm mean **and** p95 in every row/budget cell. Reverse cell order;
two prompts are still only a pilot, not independent per-token replications.
