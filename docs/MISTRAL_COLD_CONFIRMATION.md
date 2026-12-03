# Mistral confirmation: the incumbent cannot yet qualify on this WSL session

On reconnection, Windows/WSL2 GPU 0 was available (RTX 4090, 610.88,
kernel 6.6.87.2-microsoft-standard-WSL2); WSL reported uptime over two
days. This confirms access, not a reboot. The [parent clocks and design](MISTRAL_COLD_LOAN.md)
survived intact. No download, cache flush, system tuning or other GPU.

## What actually ran

Qualification, not timing: 16-token prompt, eight single-token teacher-forced
steps, same graph, precision, cache policies, CUDA worker, board cap
(2,560 MiB), cgroup memory.high/max (1,472/1,536 MiB) and no swap. The
only model-runner substitution selects frozen input IDs instead of 40–47;
warm row 4 retains its independent full-score and KV oracle. Each cell
would require finite full-vocabulary score vectors matching the per-step
digests, all 64 active KV tensor identities (one aggregate hash per step),
and the same guest bytes, direct calls, and H2D ledger. Only after all
three arms independently complete may the new endpoints be compared.

| Separate WSL scope | Observation | Decision |
|---|---|---|
| Qualification, existing base; rows 4, 48, 49 | Warm 4 passed. Stopped on row 48 at decode step 2 (12 raw vectors written); 2,002 high events. Board peak 2,538 MiB. | Rejected. No candidate launched. |
| Diagnostic, same base and inputs | This time stopped on row 48, decode step 3. Guest read **2,491,289,600 B**, **69,632 B above** model bill. Physical ledger fields matched; one additional cgroup major fault between the two post-forward samples. 1,999 high events; board 2,538 MiB. | Reproduces the *class* of failure, not the exact step. Not a clock. |
| Warm-only unchanged incumbent | Completes all nine independently verified row-4 score/KV steps; reads no scored panel input. After imports and skeleton construction: zero high events. After initial warm prefill: **1,546**, at end **1,563**. | Resource failure already present before any new input or candidate code. |

All three scopes stayed below memory.max without OOM or max events.
`memory.high` is a reclaim/throttling threshold, not an OOM limit; its
event count is neither a byte count nor a wall clock. At warm model
construction the cgroup charged 1,000.24 MiB. By the first verified
forward it charged 1,471.56 MiB: anonymous accounting rose by **756.75
MiB** while file-backed charges decreased. Do not add shmem to file, or
interpret the anonymous rise as entirely live model weights. The isolated
control identifies the phase, not the offending allocation. The 68 KiB
guest excess was not booked by the model; the coincident major fault does
not identify its file, prove causation, or measure NAND traffic.

The common prefix of both partial captures (12 × 32,000 FP32 scores)
matches byte for byte. Both are runs of the *same incumbent*, not evidence
that the candidate is correct. No qualified new rows, no timing cells
out of 48, no comparison with llama.cpp, and no change to the original
decode-p95 veto. A partial file or nonzero worker exit never opens a clock.

## Reproduce and continue

The two private children of `first-loan.s12imq` are `qualify.4ZqV4N`
and `endpoint-diag.fAHsZJ`. The [evidence identities](evidence/mistral-confirmation-pressure.sha256)
are relative to that parent. From the diagnostic leaf, offline only:

```sh
prior=$(dirname "$PWD")
python3 audit_confirmation_pressure.py "$prior/qualify.4ZqV4N" "$PWD"
```

Use fresh leaves for live diagnostics and never overwrite the two rejections.
`qualify_cold_endpoint.sh 0` stops on the first failing arm. The separate
`diagnose_confirmation_endpoint.sh` logs after, not inside, the measured
forward; `diagnose_cold_warmup.sh` stops after the independent warm history.
All use the pinned parent environment. Logs and score binaries stay outside Git.

Next: attribute the first warm forward's anonymous rise to persistent RAM
cache fills, staging copies, and allocator-held memory. Use **only warm
row 4** until headroom is demonstrable under the unchanged caps. Do not
prewarm libraries in an uncharged process or waive the guest-byte check.
If the fix changes the cache or algorithm, register a new candidate;
it cannot be counted as unchanged independent replication.

Follow-up: the [ownership study and separate startup mapping candidate](MISTRAL_WARM_OWNERSHIP.md)
measured the cache backing directly, rejected a rotary substitution,
and recovered startup scratch pages without changing model results.
The original qualification above remains rejected.
