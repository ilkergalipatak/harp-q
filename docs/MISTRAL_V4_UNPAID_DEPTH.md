# Is the unpaid-up quality opportunity concentrated in eight consecutive layers?

Register before collecting depth scores. Original existing A histories, 64 × 48
suffix targets, no E/C or new data. Six isolated **numerical paths** in one
WSL GPU 0 quality worker: original, all-unpaid-up BF16 diagnostic, and four
disjoint ranges of eight layers starting at 0/8/16/24. Within each range
use exact BF16 up weights (FP32 multiply) **only for unpaid groups**. Paid
W4, other roles and the 20/60/12/0 policy do not change. Each arm propagates
and reranks using its own activations. Require raw original/full endpoint
scores to exactly reproduce the earlier [strata study](MISTRAL_V4_ROLE_STRATA.md).

Primary question: can one quarter of the layers recover half of the full
diagnostic's mean NLL gain? For each range report window-paired NLL vs base,
PPL, halves, fraction of all-layer gain and simultaneous one-sided upper
bound for (range − base) − 0.5 × (all − base), 10,000 shared whole-window
resamples, seed 620527, Bonferroni four. Nominate only if full improves, this
upper bound is negative and both halves improve vs base. If multiple pass,
nominate greatest mean gain. These BF16 alternatives are not funded precision
schedules or proofs of additive gains. No promotion, live clocks or family move.

## Result: no single quarter recovered half the all-layer gain

WSL2, physical RTX 4090 GPU 0, Mistral-7B-v0.1, FP32, TF32 off, 4 GiB
no-swap language worker. Unchanged original and all-unpaid-up BF16 reproduced
their earlier scores byte-for-byte. The 384 materialized projection probes
agreed (max sampled relative L2 2.87e−6). Original 12.0280, all-unpaid-up
BF16 11.6548, external Q4_K_M 11.6832. The following are independent
counterfactuals on the same 3,072 A suffix targets, not successive improvements.

| BF16 on unpaid up groups in layers | PPL | Fraction of full NLL gain |
|---|---:|---:|
| 0–7 | 11.98955 | 10.17% |
| 8–15 | 12.01162 | 4.33% |
| 16–23 | 11.88868 | 36.97% |
| 24–31 | 11.90986 | 31.32% |

The four adjusted upper NLL bounds vs half the full gain were all positive
(+0.01987, +0.02141, +0.01204, +0.01280). No nomination. The late-half
pattern is exploratory; test [actual zero-sum paid W4 transfer](MISTRAL_V4_UP_TRANSFER.md)
before treating BF16 substitution as evidence about packet allocation.
Reproduce with `depth-screen`, then `scripts/audit_v4_role_strata.py D
PANEL_A REUSE Q4_A --depth-prior STRATA`. [Ledger](evidence/mistral-v4-unpaid-depth.sha256);
private archive `cef2c345964768f0b61572d46b398d3f059b52088e27b08cffd353015a12bdeb`.
Mac replay reproduced decisions and estimates to floating-point rounding.
