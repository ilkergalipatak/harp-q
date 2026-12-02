# Do the paid or unpaid FFN groups account for more recoverable language loss?

Preregistered calibration-A diagnostic after ordinary V4 and the Gram-up
candidate were compared. Keep the **original** V4 weight path, W6 attention,
W4 gate, 20/60/12/0 causal routing and correct per-layer carrier input in all
arms. Cross *within* one role: replace only the W2 endpoint (unpaid groups),
only the refinement endpoints (paid groups), or all endpoints of that role
with its original BF16-stored weight (FP32 computation). Do this separately
for all up projections, and for all down projections. Eighth arm: original
up and down together. No use of labels to rank; down is reranked using the
actual intermediate after the arm-specific up intervention. BF16 weights are
offline diagnostic access, **not** funded 2-bit packets. No speedup, quality
bound or deployable Pareto point can be claimed.

Compare 8 full-model paths on the same 3,072 suffix targets with unscaled NLL.
For the four individual strata report PPL vs original and Q4, both halves
and a family-wise one-sided 95% upper bound vs original (four Bonferroni-
adjusted whole-window bootstrap intervals, 10,000 common draws). Compute
but do not interpret the marginal changes as additive: report both within-role
interactions and the full up/down interaction. If any stratum improves PPL
by ≥1%, improves both halves and its adjusted upper NLL is negative, nominate
the single largest such gain for representation work at **actual** matched
bytes (tie by arm name). If none passes, do not select a winner based on the
smallest exploratory p-value. Report exact original-shard identity and sampled
mask/materialized-output parity. Do not open C, E or move to another family
on the strength of privileged BF16 substitutions.

## Result: target the up groups that receive no residual

WSL2, single RTX 4090 GPU 0, 4 GiB no-swap scope, Mistral-7B-v0.1.
The unchanged arm reproduced archived predictions. PPL (lower is better):

| BF16 intervention | Unpaid only | Paid only | Entire role |
|---|---:|---:|---:|
| Up | **11.6548** | 12.0727 | 11.6866 |
| Down | 11.9064 | 12.1060 | 11.9613 |

No intervention: **12.0280**; both entire roles original: **11.6684**;
external Q4_K_M: **11.6832**. Unpaid-up and unpaid-down passed the four-way
corrected screening gate. Up-unpaid yielded the largest gain: −3.103%
PPL vs baseline, halves −3.511% / −2.694%, 47/64 window wins, adjusted
upper −0.01805 nats. Its point gap vs Q4 was −0.244%, unadjusted upper
+0.682%. This is a diagnostic at an **unfunded price**, not HARP beating
Q4. Original-valued paid groups alone gave worse point estimates.
Up/down/combined interaction ΔNLL was −0.000975 / −0.001859 / +0.003999;
each two-sided 95% interval included zero. Independent materialized
endpoint dots matched in all 512 layer/arm/role probes (worst relative L2
3.33e−6). Real deployment still uses the original V4 path.

Reproduce with `run_conditional_up_wsl.sh strata-screen ROOT D`, then
`PYTHONPATH=src:scripts python scripts/audit_v4_role_strata.py D PANEL_A
REUSE_EVIDENCE REGRET_Q4`. [Ledger](evidence/mistral-v4-role-strata.sha256);
private archive SHA-256 `14556222d5a9a4336922433b2f64fa8e87292acf9ef55f49b51a031660b9293d`.
Mac replay recovered the same choice, counts and intervals to rounding.
Follow-up: [same-rate W2 scale preflight](MISTRAL_V4_UNPAID_SCALE.md).
