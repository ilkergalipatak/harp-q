# Does the Q4 quality comparison survive hybrid placement?

WSL2, single physical GPU 0. This placement sensitivity study changes
only the offload count of the pinned b6000 Q4_K_M quality executable:
14 of 33 layers instead of all 33. It does **not** time either system.
Use all 512 fixed 65-ID windows on each of the two previously scored
sources: original order, 64 targets per window, 32 windows per scorer,
batch-one independent histories. No downloads, new panels, HARP rerun,
tuning or substitution. Frozen HARP/window losses and original Q4
receipts remain unchanged. Separate fresh 4 GiB / no-swap scopes per
64-window chunk. No claim of 2,560 MiB whole-client GPU enforcement.

Before inspecting new scores: recompute per-window external NLL from all
32 raw FP32 pieces and require their stderr receipts to confirm 14/33.
Apply the original two blocking methods, seeds, and joint noninferiority
decision separately per source, replacing *only* the external window
vector. Report full vs hybrid Q4 PPL, HARP vs hybrid, both one-sided
95% upper bounds, and token argmax agreement between the two placements.
Do not use partial chunks or promotion by pooling the two sources.
This tests the placement used in decode, not the incremental execution
mode itself. Hardware clocks and native MPS admission remain separate.

## Reproduce without downloading weights

Use a fresh study with two subdirectories, `wiki` and `play`, beneath the
existing WSL experiment root. Put the tracked scorer checkout in each
subdirectory's `src/` and copy the respective *original*, sealed
`panels/{ids.npy,seal.json,chunk-{0..7}.npy}` there under `panels/`.
Allow at least 10 GiB free; keep partial outputs rather than replacing them.
Use the existing model interpreter and environment from
[the second-source confirmation](MISTRAL_SECOND_SOURCE.md), the same single
GPU UUID and eight llama.cpp CPU threads. `EXTERNAL` contains the original
`score-control`, `llama-build/bin` and `gguf-exact/mistral-q4_k_m.gguf`.
The extra model/path arguments are unused for the external-only job:

```bash
set -euo pipefail
for i in {0..7}; do for source in wiki play; do
  d="$STUDY/$source"; cd "$d/src"
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  opts=()
  if [[ $source == play ]]; then
    opts=(--second-seal 72a31c551fd75caf44ab3671b53f89eb8cd3ea56c7592dd2f6c04a23b5099541)
  fi
  "$PYTHON" scripts/launch_qlayer.py external "$ROOT" "$d" "$d" \
    /dev/null /dev/null /dev/null /dev/null --external "$EXTERNAL" \
    --chunk "$i" --hybrid-q4 "${opts[@]}"
done; done
(cd "$STUDY"; set -C; sha256sum {wiki,play}/external-{0..7}/result.json > receipts.sha256)
pin=$(sha256sum "$STUDY/receipts.sha256" | cut -d' ' -f1)
# From the auditor checkout, all path arguments absolute:
PYTHONPATH=src:scripts "$PYTHON" scripts/audit_mistral_hybrid_quality.py \
  "$STUDY" "$ORIGINAL_WIKI" "$ORIGINAL_PLAY" "$LANG_STUDY" "$MISTRAL_ANCHOR" "$pin" --raw
```

The raw replay checks per-piece inputs, score and loader hashes and regenerates
losses for both placements. A compact replay that omits `--raw` checks the
authenticated window loss/ID receipts and hybrid loader logs; it cannot
independently establish token argmax agreement. Do not treat the two JSON
outputs as byte-identical (raw coverage differs).

## Result: offload placement did not change the quality conclusion

WSL2 Ubuntu/ext4 on GPU 0, RTX 4090, Windows driver 610.88, b6000 Q4_K_M.
16 new no-swap 4 GiB chunks (32 raw pieces) completed. All loader logs
confirmed 14/33 vs 33/33 in the reference. Each showed 1,762.19 vs
4,095.05 MiB CUDA model buffers and 2,403.18 vs 70.31 MiB CPU-mapped
model buffers. These are **weight buffers**, not peaks or imposed GPU
memory limits. They do not tell us which processor executed every op.

| Source | HARP PPL | Q4 PPL, both placements | HARP relative to hybrid | Upper 95%: adjacent pairs / strata | 14 vs 33 top-1 agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText | 18.54095 | 18.55667 | −0.0847% | +0.2709% / +0.2619% | 32,768/32,768 |
| Shakespeare | 20.90124 | 20.89021 | +0.0528% | +0.5018% / +0.5293% | 32,768/32,768 |

All 32 corresponding FP32 file SHA-256s matched across placements despite
64 distinct device/inode pairs. All 1,024 window losses were identical.
Both original joint gates still pass. Only Q4 ran afresh; this is a
**placement replication of batched teacher-forced quality** on reused panels,
not a second independent sample, production token-by-token parity, evidence
that HARP and Q4 predict the same tokens, or a latency comparison.

WSL `qconfirm.935ocF/hybrid-quality-v1`. Worker `c57566e`, auditor
`56272b5`. The [ledger and report pins](evidence/mistral-hybrid-quality.sha256)
identify the run. Mac replay of the compact receipts recovered all
external PPLs, bounds and decisions. Beyond the explicit raw-only fields,
one auxiliary dynamic472 percentage differed by 1.11e−16 points between
platforms. WSL: 1,096 Python tests passed, none skipped. No new downloads.
