# Early rank handoff on the actual current down activation

The [host decomposition](MISTRAL_PROJECTION_CLOCK.md) localized the
dominant gap to down projections in both orders. Can independent work
actually overlap? Start the unchanged stable FP64 energy rank on the
current activation and enqueue a 112×int64 D2H into an owned pinned slot;
record a stream event **before** entering the unchanged lower-prefix
acquisition. Join that ticket before issuing any upper read. No
prediction of future routes, next-token input, unsigned data or reuse
of another layer's result. Exactly 896 extra host bytes of named pinned
storage plus one event, unchanged GPU and no-swap cgroup caps. No
new shard, panel or adaptive tuning. This is a separate experimental
worker; the reference reader and default serving order stay unchanged.

Before timing: run three balanced orders Q/E/F, E/F/Q, F/Q/E on WSL
GPU 0; Q = original depth-64 queue, E = same queue with early pinned
rank handoff, F = full upper. Match the prior 16-token qlang prompt,
two width-one warmups and six width-one measured positions. Unfenced
whole-forward time ends at host logits; no diagnostic projection clock.
Validate all scores, up/down routes, tiers, prefix bytes and SQE/CQE
traces against pinned controls. Check one actual rank ticket per
selected layer and width-one position; report how many were already
ready on return from acquisition. Do not infer saved wall time from
the amount overlapped. Record all block means and p95. Require E to
beat Q by at least 5% on **both** metrics in **each** order before
keeping a serving change. Report comparison to F separately. Small
repeated-position internal check only; no production percentile or
external performance claim.

### Reproduction

Use the pinned `17008b7` serving source and a **second, disposable copy**
for E. Never patch the active serving tree. Check its worker hash, apply
`git apply --unidiff-zero scripts/studies/mistral-rank-overlap.patch`
in the copy and verify the new worker hash before running anything:

| Worker | SHA-256 of `scripts/fallback_history_device.py` |
|---|---|
| Q and F | `8d13a94edd536ecc6173a60a9716ff08da56f908b7af6ea2c969650184d17c4e` |
| E | `50a932ba82a1e79e4a53a4d0639341bd041d456268fed9890b9dff7f0bac2bb1` |

Keep each scope's source imports local to that tree. In the registered
order above, create a fresh `bN/queue|early|full` directory and invoke
the same launcher with canonical absolute inputs (no projection clock):

```sh
PYTHONPATH="$SRC/src:$SRC/scripts" "$PY" "$SRC/scripts/run_fallback_history_wsl.py" \
  "$ARM_DIR" "$ROOT" "$ORIGINAL" "$MC1" "$SHARED" "$MAPS" "$PROBE" "$GROUP" \
  "$ROW_INDEX" "$UP_QUEUE" "$CRC" "$BASE_KERNEL" "$DOWN_KERNEL" "$LEAVES" \
  "$TABLE" "$QLANG_FIT" --arms "$MODE" --down-ring "$DOWN_RING"
```

Q and E use `decode-queue` and the qualified compact fallback CUDA op;
F uses `decode-full` and the full-MC1 CUDA op. The parent launcher
sets up the read-only per-arm file visibility and private memory budget.
Do not pass the external Q4 scores, prior results, oracle route tape or
published-document panel to a worker. Replay the complete crossover via
`scripts/audit_rank_overlap_clock.py OLD_DECODE_QUEUE_ROOT STUDY_ROOT
NINE_RESULT_SHAS` with chronological hashes.
