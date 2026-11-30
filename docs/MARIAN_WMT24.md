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
