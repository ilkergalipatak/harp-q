# Granite: prompt-only generation on the bounded native engine

The earlier 32-position [layout study](GRANITE_CONTEXT32.md) checked full
scores and ordered routes on genuine greedy histories, but the native
worker received all 32 IDs. Test a separate binary that **does not receive
the continuation**. This is an end-to-end correctness gate, not a clock or
independent language-quality confirmation. Do not replace or rerun ABBA.

* Freeze before running: use only the 16 previously registered prompts
  (two eight-prompt waves, each preceded by the two old unscored warm-ups),
  16 input IDs per request, no early EOS. Same seed-free greedy decoding,
  shared model, routed W6 experts, top-two W8 residuals, GPU KV and lazy
  fixed map. Coalesced extent reader only; test both 224/288 and 384/320
  MiB host/tracked-device caps. No downloads, data selection or tuning.
* Only each wave's prompt-only file is mounted. No oracle, reference
  logits, routes, continuation IDs or computed activations in the worker
  mount. At positions 16–31 feed the lowest-index argmax of the **previous
  native** full-vocabulary row. Keep scores and consumed IDs for auditing;
  the final scores at position 31 are checked, but their argmax is not
  counted as a 17th generated token. No active KV offload.
* Reject missing/extra/invalid prompt IDs, nonfinite logits, a tie broken
  differently from first argmax, nonfresh output, or an unqualified scope.
  For every position audit the input and native choice against actual raw
  scores before comparison to the sealed independent quantized oracle.
  Require exactly 256/256 autonomous continuation IDs, 512/512 full score
  rows and 12,288/12,288 ordered layer choices **at each cap**, under the
  original budget and measured per-request traffic with no new reads.
  Record failures without replacing the prompt or relaxing the threshold.

## Reproduction (no weight downloads)

Use a **new** `$CTX/self-feed-v1` as `STUDY`. Outside the isolated
workers, `PYTHONPATH=src:scripts python scripts/granite_self_feed.py
"$CTX" "$STUDY"` writes only `prompts-0.txt` and `prompts-1.txt`
(the runner also pins their SHA-256s). Do not mount the parent study,
old continuation files or the complete prompt manifest inside workers.

From source `d7e5cda`, build `harpq_granite_full` separately in
`$STUDY/{tight,wide}/build`, CUDA explicitly ON, SM89, CUDA 12.9 and
G++12, Release, CONTEXT32 and ATTENTION32 ON, TIGHT_FULL ON/OFF. Pin
both binaries before execution. The new mode copies the native score
row once into the existing diagnostic path, records the first argmax
and reuses that ID directly in the C++ embedding lookup. No CPU model
or Python token selection is involved.

For each budget and wave 0,1, in that order, use
`bash scripts/run_granite_layout.sh ROOT SRC NATIVE_STUDY BUDGET free32
EXE_SHA extents WAVE ORACLE_SHA`. The parent `NATIVE_STUDY` is the one
containing `context32-v1`. After four successful processes, pin the two
binaries and four `period.json` files (relative to `STUDY`) in a single
SHA-256 ledger. Run `granite_self_feed.py "$CTX" "$STUDY" --ledger LEDGER`
outside the worker; replay the same evidence on Mac. Do not use these
untimed runs to update ABBA or claim production throughput.

## Result: the bounded native engine autonomously reproduced the continuations

All four GPU 0 workers passed. At **each** cap, all 256 generated IDs,
512 × 49,152 finite score values (512 complete rows) and 12,288 ordered
layer routers matched the independent quantized oracle on the 16 measured
prompts. Each new ID was the first argmax of the previous actual native
row, including the first and last continuation inputs. The two unscored
warm-ups were checked separately in each wave. Same prompts at both caps:
these are **not** 512 different continuation positions.

| Host / tracked GPU cap | Maximum host / tracked GPU bytes | Guest expert-file bytes, all 32 positions | Expert H2D bytes |
| --- | --- | ---: | ---: |
| 224 / 288 MiB | 234,881,024 / 290,611,312 | 128,289,472,512 | 125,516,414,976 |
| 384 / 320 MiB | 320,528,384 / 321,282,160 | 109,423,951,872 | 117,906,210,816 |

Both budgets reproduced their own earlier matched-history byte bills.
Four distinct 0-swap cgroups, no OOM; no additional data, no expert
preload or active-KV offload. These are systems/numerical results against
the quantized reference, **not** original-BF16 equivalence or a speed
test of the new mode. Mac and WSL independently produced identical report
bytes. [Prompt, binary and worker seals](evidence/granite-self-feed.sha256).
The release passed 1,036 Python tests on WSL; on Mac the same suite passed
with 27 explicit platform skips and the CPU-native checks passed.
