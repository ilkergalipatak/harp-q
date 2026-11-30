# Frozen external Marian translation confirmation

Protocol set before opening any WMT segment, computing its model scores,
or tuning the selector. Use only the approved English → German WMT24++
file at Google revision `fd7405c06494bc66a57b25f55d217a72f96e60dc`,
publisher Git blob `c9364c8e1e089e848b674b9990c0c7ec903e4847` (844,048 B).
[Publisher schema and citation](https://huggingface.co/datasets/google/wmt24pp).
Use the post-edited `target`, not `original_target`. No WMT examples for
selection, calibration, early stopping, prompt edits or fallback tuning.

Filter only flagged bad sources, empty strings, duplicate exact source or
target (canonical order by segment ID), or examples exceeding Marian's
512-token positional capacity on either side. Retain counts by exclusion.
Select 256 from the eligible pool, taking one per document per round.
Order documents by SHA-256 of `harpq-wmt-doc-v1:` + document_id and rows
by SHA-256 of `harpq-wmt-seg-v1:` + segment_id; cycle documents until 256.
Require at least 32 documents. Freeze token IDs, domains, document and segment
IDs, and the panel digest before any model run. Do not include reference
strings/data or large results in Git.

Full six-decoder-fc2 arms: FP32 originals, W4 only, full W6, static band
indices [0,4,0,3,5,3] from the previous authored calibration and unchanged
dynamic activation-energy policy. Same cross-attention, all other weights
FP32. Teacher forcing scores all targets including EOS on fixed IDs.
Free generation: greedy, batch 1, no sampling or teacher tokens, stop at
EOS or min(511, max(32, 2 × source tokens + 16)) new tokens; report cap hits,
do not drop them. Run dense quantized controls for quality and verify the
streamed dynamic path on this panel. No comparison of these clocks to an
optimized GPU engine. Store token IDs and sufficient statistics, not a giant
vocabulary logit archive.

Report token-weighted NLL, corpus chrF2 (case-sensitive, no whitespace,
character orders 1–6, beta=2, no word order), agreement and logical/file/H2D
bytes separately for teacher and free generation. Paired document bootstrap
5,000 draws, seed 620411. Quality advantage over equal-byte static requires
an upper one-sided 95% NLL-difference bound <0 AND lower one-sided 95%
chrF2-difference bound >0. A tie or failure is not a win. Separately report
whether the corresponding upper PPL-ratio bound vs FP32 is <=1.01 and
the lower chrF2 difference is >=−1.0 point. Neither passing nor failing
this panel establishes all-weights Marian compression or general translation
quality; keep the original short pilot in the record.

Panel frozen before scoring: 998 rows, 38 flagged, two exact duplicates,
no empty or overlength rows, 958 eligible. The 256 segments span 170
documents and 18,215 target tokens including EOS. Panel SHA-256:
`b52fec53912fe62679f35e9f5db55cfa3aaf20a28edd33cf948ebb2830630842`.

## First result: dense teacher-forcing controls (not SSD runs)

All five arms, GPU 0, 256 segments, one at a time, TF32 off:

| Six decoder fc2 projections | Target NLL | Correct top-1 / 18,215 |
| --- | ---: | ---: |
| Original FP32 | 1.547569 | 12,374 |
| W4 | 1.566525 | 12,308 |
| Full W6 | 1.551167 | 12,367 |
| Static W6 band | 1.563017 | 12,320 |
| Dynamic W6 band | 1.561296 | 12,341 |

Dynamic beat static in 142/256 segments; paired mean NLL difference
−0.001721, one-sided document-bootstrap upper 95% −0.000859. The **NLL
half** of the equal-byte test passed. Against FP32 the PPL ratio was
1.01382 (upper 1.01537): the separate 1% margin **failed**. Free-generation
chrF2 and streamed WMT parity remain outstanding, so no claim of improved
translation quality. Do not pool WMT with the twelve authored sentences.
WSL archive: `wmt-study/teacher-audit.json` under Marian, SHA-256
`8aa292d4d2c990875f1e2d605730f8513a821947ecb0d4da12242dc3dadeda7e`.

## Replaying the free-generation and physical controls

Run `scripts/split_marian_free.py PANEL VIEW_DIR` on the original sealed
panel. The free view contains only segment IDs and English source IDs
(SHA-256 `f7cd7ed508850d7ea032d4f46142778ff8733bcdb0fcb55d591b8e9097dfa606`).
The separate teacher view adds target IDs, not reference strings
(`f4a0cd771b10a72b3a0ff51b447238c7d01622fcb10031ad41da4f32b999f8b1`).
Each arm needs an empty output directory. On the profiled WSL2 GPU 0, run
one arm at a time with a 4 GiB/no-swap cgroup, no network, TF32 off and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Hide the original model, full WMT
panel, tokenizer and other arms' outputs from the worker. Bind read-only
the stripped six-fc2 core and sealed calibration. For a dense arm bind
the independent original/W4/W6 oracle directory, **not** the pack. For
a physical arm bind the pack and pinned native checksum library, **not**
the oracle directory. Commands below are inside the respective namespaces:

```sh
# ARM = fp32, w4, full, static, dynamic
python scripts/run_marian_wmt_generate.py "$ARM" "$FREE" "$CORE" "$ORACLE" "$CAL" "$OUT"
python scripts/run_marian_wmt_generate.py stream "$FREE" "$CORE" "$PACK" "$CAL" "$OUT" --lib "$CRC"
python scripts/run_marian_wmt_generate.py teacher-stream "$TEACHER" "$CORE" "$PACK" "$CAL" "$OUT" --lib "$CRC"
```

Greedy means raw-logit argmax, no logits processors or beam search; preserve
KV state only within each sentence. Only the six fc2 projections are under
test: the remaining FP32 model and KV stay on GPU. Every 16 segments produce
a hash-linked part; the worker seals a manifest only after 256. The separate
scorer `scripts/audit_marian_wmt_generate.py` takes manifest hashes in order
`fp32 w4 full static dynamic stream teacher-stream`. It sees the tokenizer
and original references only after inference. The [SacreBLEU v2.5.1 chrF
definition](https://github.com/mjpost/sacrebleu/blob/v2.5.1/sacrebleu/metrics/chrf.py)
is the scoring convention; integer per-segment sufficient statistics permit
CPU replay without model weights, reference strings or generated text.
Teacher parity compares the incremental physical worker to the previously
frozen dense full-sequence teacher control. Free parity instead compares
two independent incremental trajectories, including their selected bands.
