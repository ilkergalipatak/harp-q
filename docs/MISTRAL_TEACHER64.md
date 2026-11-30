# Can the physical packet worker reproduce a scored 64-position history?

Registered before launching GPU workers. WSL2 GPU 0 only; no new data,
weights, placement tuning or clock. Use row zero in the original order
of each 512-window confirmation panel (WikiText and Shakespeare),
regardless of its loss. Reuse sealed model, map, 59 eight-page bands per
layer, offline sandbox and eight-thread host worker. Give the worker
only the first 64 IDs, never the final shifted target, other rows or prior
scores. This is teacher forcing: consume the fixed next input even at EOS;
do not claim free generation or 128 independent texts.

Run a separate dense quantized causal forward without KV on each row at
4 GiB host RAM. Then run the physical worker sequentially: WikiText 2 GiB,
Shakespeare 4 GiB, WikiText 4 GiB, Shakespeare 2 GiB; zero swap throughout.
Carry actual GPU KV from the 16-position layerwise prefill through 48
single-position steps. Compare *all* FP32 logits and selected page sets,
not just top-1. Keep the established physical-vs-dense tolerance (max
absolute logit error ≤0.003, max relative row norm ≤0.0001, zero changed
greedy IDs and zero changed page sets; within-set ordering is descriptive).
Require bit-identical scores and selections across host budgets. For the
link to the scored 64-window-batch ref, require both dense and physical
64-target mean NLL within 0.0001 nat/token of that row's archived HARP loss.
Verify packet traffic, actual input histories, scopes, no OOM, quota,
and prefill and continuation separately. Preserve a failed numerical
gate even if the NLL gate passes. No inference about whole-client VRAM,
NAND or latency against llama.cpp from this check.

### Reproduction

Start with a new private study directory on the profiled WSL host;
put worker checkout `0465f80` in `STUDY/src` and copy the authenticated
`rows.sha` and `leaf-queue.so` from `micro-layer-v1`. Use the existing
offline model interpreter and libraries, exact GPU 0 UUID, eight OMP/MKL
threads, one OpenBLAS thread and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
From that checkout with `PYTHONPATH=src:scripts` and absolute paths:

```bash
set -euo pipefail
"$PYTHON" scripts/launch_qcompact.py teacher64 "$ROOT" "$STUDY" "$SWAP" \
  "$LANG_STUDY" "$ANCHOR/packs" "$SHARED" "$CRC_LIB" "$FUSED_LIB" \
  --quality-panels "$WIKI/panels/ids.npy" "$WIKI/second-source-score-v1/panels/ids.npy"
(cd "$STUDY"; set -C; sha256sum g*/{result,scope-start,scope-end}.json > receipts.sha256)
pin=$(sha256sum "$STUDY/receipts.sha256" | cut -d' ' -f1)
# From auditor checkout 5977a0e:
"$PYTHON" scripts/audit_micro_teacher.py "$STUDY" "$pin" "$WIKI" "$WIKI/micro-layer-v1"
```

A failing scope remains in its directory. The model processes do not mount
the supervisor's panels or reference outputs. Replaying this functional
check requires the six score/selection archives and receipts, authenticated
reference metadata and IDs, but not the weights or a GPU. The `passed`
field is the numerical decision; a successful auditor exit alone is not.

**Follow-up registered after the first WikiText physical arm:** a changed
page set appeared already at position 8. To distinguish reference length
from deployment differences in prefill, run two fresh dense workers on
the *same first 16* inputs rather than 64, changing neither method nor
threshold. After all six primary jobs close, use a new study and the
same launch command with `--oracle-prefix-only`. Compare dense16 vs
dense64[:16] and each physical prefill vs both. This diagnoses only the
first 16 positions, not continuation or the cause of every changed page.
It cannot overturn a failed primary gate.
