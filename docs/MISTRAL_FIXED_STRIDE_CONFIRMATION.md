# Prospective replication of the fixed paired-stride read rule

HQRPAIR1's stride was a **control**, not the successful candidate: on 32
odd development histories it was +0.85% PPL vs native Q4, upper +2.77%.
The separate-role experiment also failed. Do not promote either. The new
question is whether this single, now frozen rule independently clears the
original +1% quality margin at the existing payload cap.

Before any new language score, sample 256 training-source WikiText windows
with seed 620733, the established 64-token buffer and 12-gram exclusion,
replaying the earlier panels through E. Also exclude W4 fit/gate and
all 64 layer-value windows. Verify the latter windows against their sealed
original offsets. Split by original row modulo four for four GPU batches;
reassemble in original order for one prespecified decision. No scores on
C/E, no gate/up role changes, mask rotations, centroid tuning, restarts
with more histories for a marginal miss, or alternative winners.

Use the exact HQRPAIR1 bank and existing 448-byte stride plan. Verify the
expected actual reads on every pass; compare with the unchanged native
llama.cpp Q4_K_M on the same positions 16–62 of each 64-ID input (47
observed next-token targets). Primary: ratio of aggregate PPLs, two
contiguous 128-window halves, and one-sided 95% upper over 10,000 paired
resamples of 256 whole windows, seed 620734. Require each half and upper
<=+1%. Score/loss receipts and panel data remain on WSL. A pass only
licenses independent matching of memory and single-request latency vs Q4
and HARP controls, not automatic promotion to another family or a paper.

## Outcome — the 1% quality margin did not replicate

All four HQRPAIR1 jobs and all four matched llama.cpp Q4_K_M jobs finished
on physical GPU 0 of the Windows/WSL2 host. Token IDs, toolchain, model
hash and eight distinct 4 GiB no-swap scoring scopes were verified.
The frozen sampler excluded 1,617 earlier intervals. There were 256
distinct histories and 12,032 observed next-token targets; the bootstrap
unit was a whole history, **not** a token.

| Comparison, lower is better | Result |
|---|---:|
| Native llama.cpp Q4_K_M PPL | 13.00608 |
| Frozen recoverable paired stride PPL | 13.66046 |
| Relative increase in PPL | +5.031% |
| One-sided 95% paired upper | +5.866% |
| First / second 128 histories (original order) | +4.674% / +5.390% |

Every constrained pass read all mandatory parent bytes (1,174,405,120 B)
and exactly the 1,904 planned child offsets (499,122,176 B); none of the
remaining 1,680 children was read. This saves 420 MiB of gate/up payload
**per layer-major panel pass vs reading every child**, not 420 MiB/token,
VRAM, or physical SSD traffic. Four separately read panels are not four
distinct model banks. The raw external logits were verified against
their eight file hashes, matched to each wire input, and all 256 observed
per-window losses recomputed with maximum absolute discrepancy **0.0**.

The development point estimate (+0.848% on 32 windows) did not generalize.
This rejects this static precision placement at this byte cap; it does not
reject paging, the exact full endpoint, or all adaptive policies. Freeze
this panel as a spent development confirmation: no tuning on its losses,
additional histories to rescue the rule, serving change, timing claim or
promotion to Marian/Granite. A different candidate must first earn a new
quality gate. See the [study hash ledger](evidence/mistral-recoverable-pairs.sha256);
the WSL aggregate `confirmation/result.json` binds all twelve per-run
score, reference and demand-read receipts. No model, text or logits in Git.

Reproduction on the private WSL study directory: use
`PYTHONPATH=src python scripts/audit_recoverable_confirmation.py STUDY`
with the original score packages and raw logits. This command verifies the
frozen run, not a portable substitute for the private inputs. The separate
[exact transport price check](MISTRAL_RECOVERABLE_TRANSPORT_PRICE.md)
uses no text or language scores.

**Next research question (not a result).** On calibration histories only,
measure loss against exact Q4 on a nested read-budget ladder: 1,904,
2,464, 3,024 and all 3,584 of the same children. That is 476, 616, 756
and 896 MiB of optional reads on top of the identical 1,120 MiB parent
payload. Freeze the order of the unpaid stripes before scoring, preserve
every earlier purchase, and report every point, including the full
same-backend endpoint and the external control. This separates what extra
precision buys from a change of routing. It cannot validate the original
cap at a higher price; do not reuse the 256 histories for fit or selection.
