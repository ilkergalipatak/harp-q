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

## Measured result

**W6/30 is now a real full-model streaming path.** Two different sealed
prompts, 16 serial prefill steps plus 11 decode forwards, 12 greedy outputs
per prompt, batch 1. No reference logits, BF16 FFNs, future tokens or Windows
user drive in the live process. Independent dense no-KV oracle used its
already-emitted histories. All 24 emitted IDs and all 1,728 distinct ranked
lists (including deep-slot order) matched. Worst relative per-position logit
L2 4.39e−6; max absolute next-token NLL error 1.45e−5 nat. Across budgets
and strict/proof modes all 27×32,000 live FP32 scores per prompt were
bit-identical. Row 32's generation differs from the old W6/23 implementation:
do not present its historical times as a same-history comparison.

| Prompt | Host cap | Strict mean / p95, ms | Reused proof mean / p95, ms | Mean / p95 reduction |
|---|---:|---:|---:|---:|
| 0 | 2 GiB | 2960 / 2974 | 2757 / 2783 | 6.8% / 6.4% |
| 32 | 2 GiB | 2964 / 2983 | 2801 / 2846 | 5.5% / 4.6% |
| 0 | 4 GiB | 1994 / 2017 | 1591 / 1743 | 20.2% / 13.6% |
| 32 | 4 GiB | 2013 / 2035 | 1626 / 1747 | 19.2% / 14.2% |

11 warm positions per cell, p95 by linear interpolation. These are descriptive
paired histories, not a cross-runtime benchmark; strict first and proof second
with cell order reversed. GPU 0, NVIDIA RTX 4090 driver 610.88, SM89 via CUDA
12.9, GCC 12, PyTorch 2.7.1+cu126, Transformers 4.51.3, WSL2 kernel 6.6.87.2,
guest ext4. Same synchronized embedding-to-greedy-ID boundaries as the
[23-group experiment](MISTRAL_LIVE_FUNDED.md). No swap, 1,728 MiB PyTorch
allocator limit; 1,652,555,776 B reserved in the strict worker. Not a board-level
VRAM measurement. Warm proof hits: 95.55% and 95.72% of actual 960 extents
for rows 0 and 32. Every fresh extent was re-read and all purchased leaves
were SHA-256 checked, including on a proof hit. The proof path **did not**
meet the 10% all-cell gate; leave it opt-in.

Every healthy position read 422,051,840 B of optional packets, in 960 guest
O_DIRECT reads. Each warm position read 422,060,032 B in total at 4 GiB
or 2,174,558,208 B at 2 GiB. The latter re-reads compulsory parents. Host to
device: 2,495,698,944 B per warm step (including the embedding), plus 7,168 B
of slot indices; KV stays on the device. Equal *file* bytes to W6/23 did
not mean equal payload transfers. Each rank-ordered compact child stage
holds 12,843,968 B; no unpurchased fourth leaf in shallow slots.

On a fresh study path with the sources in `src`, build with
`bash scripts/run_w2_first_wsl.sh kernel-wide ROOT STUDY`. Check library
SHA-256 `f4446ae331dc359ca7971343829c4e18bf76d39975a4e41d127c4e70dad51e63`.
Reproduce with the existing isolated launcher, using mode `wide` or
`proof` and the pinned `harpq_wide_live` SM89 build; see
[`audit_wide_live.py`](../scripts/audit_wide_live.py).
WSL root `mistral-wide-live-v1`, source checkpoint `70e7353`.
The model-free Mac audit agreed on all decisions, routes, bytes and timing;
one mean NLL differed by less than 7e−17 nat. These production checks do
not change external language quality: [equal-budget scores](MISTRAL_EQUAL_LEAVES.md).
