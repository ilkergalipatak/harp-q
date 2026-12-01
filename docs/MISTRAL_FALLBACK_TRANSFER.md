# Frozen missing-tail table: same-model development transfer

Before opening any new losses, freeze the previously learned 80 B table,
the complete 112/224 down and 59/448 up policy, W6 gates and all other
prefixes. No further fit or position selection. Use all 64 previously
designated PROMPT_DEV windows from the existing training corpus in their
original order, two contiguous halves of 32 because the independent
FP32 oracle has that batch shape. Verify intervals do not overlap the
qlang fit. Run ordinary and learned, two halves each, in four separate
GPU 0/4 GiB no-swap sessions **after** the serving clocks. Reuse sealed
shared tensors and complete progressive frames; no BF16 projection
weights, Q4 predictions or publication reserve visible to the worker.
Teacher-forced batch oracle, not serving memory or latency evidence.

Primary (within-method): on positions 17–64 use a one-sided paired
whole-window bootstrap, PCG64 620476, 10,000 resamples; require upper
95th percentile of learned minus ordinary NLL <0 and mean all-64 change
≤0. Comparator: same target IDs vs previously sealed llama.cpp Q4_K_M;
require learned suffix upper ≤log(1.01), i.e. at most +1% relative PPL.
Report prompt, suffix and all-target mean relative PPL; do not treat the
4096 target positions as independent trials. Joint pass only if both
pass. This frequently used development panel is disjoint from the
candidate's initial language fit but is not publication test data. A
failed arm must be reported, with no retuning on these 64 windows.

## Development outcome

Four isolated full-model GPU 0 computations passed (2×32 windows per
arm, 224 projections and 5,880,938,496 complete-frame bytes per batch).
Both arms used the same package, quota and shared tensors. Every target,
route-array identity and prefix/omission witness was accounted for;
all 32 learned parent-change counts matched the prior fit. The controls
were not rescored on an alternative subset. Mac reproduced the WSL
report byte-identically, including an independent bootstrap via sample
multiplicities. No serving measurements in this table.

| Relative PPL change, lower is better | Prompt 16 | Suffix 48 | Suffix one-sided upper 95% | All 64 | Suffix windows favoring first arm |
|---|---:|---:|---:|---:|---:|
| Learned vs ordinary missing-tail | −0.665% | −0.438% | −0.301% | −0.495% | 46/64 |
| Learned vs Q4_K_M | −4.875% | +0.212% | +0.940% | −1.085% | 30/64 |
| Ordinary vs Q4_K_M | −4.239% | +0.654% | +1.396% | −0.592% | 26/64 |

Suffix PPL: 11.99882 learned, 12.05166 ordinary, 11.97340 Q4_K_M.
Both registered development criteria passed. The learned upper bound
has only ~0.060 percentage points of room below +1%; the point estimate
is worse than Q4, **not evidence of superiority**. Earlier failed tests
of other candidates remain failures. The [queued serving crossover](MISTRAL_DECODE_QUEUE.md)
also still trails full upper in latency. Neither execution used the 67
reserved documents. Freeze the candidate and keep development, independent
quality, and matched-budget systems claims separate. A follow-up can
check the real incremental shape on predeclared development histories;
the 64-window oracle should not be reported as 64 streamed sessions.

Recovery under `down-fallback-v1/dev-transfer-v1`: see [source, worker
and result pins](evidence/mistral-fallback-transfer.sha256). Run
`bash scripts/run_mistral_fallback_transfer_wsl.sh ROOT STUDY PY DEV_DIR
FIT_SEAL SHARED ORIGINAL MC1 MAP CRC FIT_GATE TABLE` in the existing
offline WSL environment. Recompute via `scripts/audit_fallback_transfer.py
RUNS DEV_NPY SEALED_Q4_JSON QLANG_LEARNED_JSON FOUR_RECEIPT_SHAS`
with pins in ordinary-0, ordinary-1, learned-0, learned-1 order.
