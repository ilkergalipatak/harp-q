# Second-source confirmation for the fixed Mistral eight-page policy

Prospective, before selection or scoring. This is the missing *quality*
replication of the [WikiText confirmation](MISTRAL_512_CONFIRM.md), not a
repeat clock on the short historical Shakespeare requests. No new source,
checkpoint, quantizer, recipe selection or calibration. Use the already
authorized Tiny Shakespeare file (SHA-256
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`);
the fixed Mistral tokenizer must give 361,972 IDs without BOS/EOS.

* Before any scoring, take exactly 16 windows from each of 32 positional
  strata, seed 620430, 65 IDs per window. Keep a 64-ID gap from every prior
  Shakespeare interval and between windows. Check the actual source slice
  against the stored IDs, including both historical clock requests. Their
  514 known intervals are **not** 514 new samples. Reject shared contiguous
  12-ID spans with previously used panel rows, the WikiText confirmation,
  historical WikiText test intervals, or another chosen window. Keep the
  same two development panels and 511 anchor neighborhoods in the blocklist.
  A quota or identity failure stops the experiment; do not try another seed.
  Seal the whole panel and eight 64-window chunks before scoring anything.
* Use the four unchanged WikiText arms, sealed map, score executable, GGUF
  and offline admission. No search on these new IDs. Score 32,768 identical
  teacher-forced targets per arm, preserving every window and failure. Same
  decision code, adjacent-window-pair resampling and independent coarser
  check using the 32 strata. Require at **both** block sizes the frozen
  candidate's one-sided 95% upper PPL ratios ≤1.01 vs llama.cpp Q4_K_M
  and ≤1.005 vs dynamic472; mean NLL below matched staticmicro.
  Report both sources **separately**, even if the direction reverses.
* WSL GPU 0 only, after Marian's clock; direct physical latency and full
  client memory are **not** measured by the quality scorer. Even a pass on
  both texts would not supply the absent two-budget external speed test.
  Shakespeare is one literary source; positional strata are not independent
  books or models. Keep raw text, token IDs, scores and weights out of Git.

**Reproduction.** The WikiText freezer command now also accepts
`--shakespeare PLAY_TXT SEALED_WIKI_PANELS`; all earlier input paths and
eleven ordered prior directories are unchanged. Use a **new** output path.
Read the pre-score SHA-256 from the freezer's output, retain it separately
from the score workers, and use an empty scoring directory containing
only the released source under `src/`:

```sh
bash scripts/run_mistral_second_source.sh "$parent" "$study" "$panels" "$pre_score_sha" \
    "$external" "$anchor" "$lang" "$model" "$crc"
```

The shell requires at least 6 GiB of free disk before starting (the 16
external raw logit pieces alone total 4,194,304,000 bytes); it never
deletes an older result. Workers see a single 64-window chunk, not the
full panel file or prior outcomes. To replay without weights:

```sh
PYTHONPATH=src:scripts python scripts/audit_qconfirm.py "$study" "$lang" "$anchor" \
    "${ordered_sixteen_manifest_pins[@]}" --second-seal "$pre_score_sha"
```

Use `--raw` on the host holding the full external logits. The same audit,
without `--second-seal`, reproduced the original WikiText report bytes.

**Pre-score admission (2026-11-30).** Offline WSL freezer `a2cffb5`
selected all 512 windows without changing any quota. [Ten pinned files](evidence/mistral-second-source-panel.sha256)
in `qconfirm.935ocF/second-source-v1/panels`. Before any scoring the Mac
reassembled all eight chunks, verified all 32 positional quotas, all 514
guard intervals, and cross-checked 12-ID exclusions against the 11 sealed
historical panel archives, the four earlier clock requests, both development
panels, the WikiText confirmation and between chosen windows. The WSL
freezer additionally checked the original tokenized sources, historical
WikiText intervals and training-anchor neighborhoods. This is input
admission only, not evidence for noninferiority on Shakespeare.

## Result: the unchanged quality candidate passed on the second source

WSL2/ext4, RTX 4090 GPU 0, driver 610.88; batch of independent 65-ID
histories, 64 targets each (HARP 64 windows per chunk, external in two
pieces of 32); four arms, **32,768 identical targets per arm**. The
Q4_K_M scorer used 33/33 GPU layers for quality. Each worker had a 4 GiB
host cap and no swap; no claim about a 2,560 MiB total GPU client limit.

| Shakespeare arm | PPL | HARP candidate vs arm | One-sided 95% upper PPL change: adjacent pairs / strata |
| --- | ---: | ---: | ---: |
| HARP eight-page (candidate) | 20.90124 | — | — |
| llama.cpp Q4_K_M | 20.89021 | +0.0528% | +0.5018% / +0.5293% |
| HARP dynamic472, single pages | 20.82849 | +0.3493% | +0.4502% / +0.4577% |
| Matched static eight-page | 21.30999 | −1.9181% | −1.7286% / −1.7518% |

Both resampling schemes passed the unchanged joint rule. The candidate
beat the external comparator on 256/512 windows, dynamic472 on 200/512
and equal-band static on 393/512. The sign vs Q4_K_M changed across
sources (WikiText −0.0847%, Shakespeare +0.0528%); the noninferiority
decision did **not**. Thus the ≤1% quality claim has now been tested on
two distinct sources, **not** 65,536 independent examples, all literature,
free generation, or an equal-memory external throughput benchmark.

WSL audited all 16 external raw-FP32 logit pieces. Mac independently
replayed every worker receipt and ID subset; PPLs, raw NLL deltas and
intervals, external comparisons and all decisions matched. **Not
byte-identical JSON**: only the displayed `primary.dynamic472.upper_pct`
differs by 1.11e−16 percentage points (two binary64 ULPs) after
`100*expm1` of the identical log limit. Both original report digests are
in the [result ledger](evidence/mistral-second-source-quality.sha256).
No rerun or threshold adjustment. Source `a643795`, isolated archive
`qconfirm.935ocF/second-source-score-v1`. All 1,048 Linux Python tests
passed with no skips; Mac full check had 27 explicitly platform-only
Python skips. Next gate: real physical eight-page decode against the
same external runtime at **both** matched host/GPU envelopes; report
cold first token separately. Internal layout clocks cannot replace it.

## Secondary analysis: does the panel average hide losses on individual windows?

**Yes, relative to Q4_K_M.** This is a post-hoc description of the two
*existing* confirmation panels, not a new holdout, selection rule or speed
experiment. The registered 1% margin applies to **panel PPL**, not to each
64-target window. For each window take `100 * expm1(NLL_candidate − NLL_control)`
using matched teacher-forced targets. Negative is better for HARP-Q.
The panel column transforms the mean NLL difference, not the mean of window
percentages. Other percentiles below are empirical nearest ranks (p95 is
observation 487 of 512), not confidence bounds.

| Source / control | Panel PPL change | Window p05 / median / p95 | Worst window | >5% better / >5% worse, of 512 |
| --- | ---: | ---: | ---: | ---: |
| WikiText / llama.cpp Q4_K_M | −0.085% | −8.52 / +0.22 / +7.51% | +13.63% | 64 / 62 |
| Shakespeare / llama.cpp Q4_K_M | +0.053% | −9.15 / −0.04 / +10.28% | +20.76% | 85 / 92 |
| WikiText / fixed eight-page bands | −1.579% | −9.04 / −0.68 / +1.60% | +6.71% | 61 / 1 |
| Shakespeare / fixed eight-page bands | −1.918% | −8.52 / −1.26 / +1.59% | +3.57% | 70 / 0 |
| WikiText / dynamic single pages | +0.082% | −1.47 / +0.12 / +1.54% | +2.94% | 0 / 0 |
| Shakespeare / dynamic single pages | +0.349% | −1.54 / +0.24 / +2.64% | +6.87% | 0 / 4 |

Are the >5% regressions against Q4 specific to grouping pages into bands?
The complete matched counts against the **same** external reference are:

| Compared with dynamic single pages | Both policies lose >5% | Eight-page only | Single-page only | Neither |
| --- | ---: | ---: | ---: | ---: |
| WikiText | 51 | 11 | 8 | 442 |
| Shakespeare | 78 | 14 | 5 | 415 |

Thus 51/62 and 78/92 of the eight-page policy's >5% losses persist with
single-page selection. Removing grouping alone would not remove most such
cases. This does not identify a cause (quantizer, external implementation,
text difficulty, or any specific layer). Relative to the equal-budget static
selection, the adaptive candidate was better on 352/512 and 393/512 windows.
Report the average benefit **and** the external tails. Do not claim uniform
quality, tune on these windows, count tokens as independent texts, or equate
a PPL loss with the percentage of wrong generated answers.

**Reproduction.** Source `7aafaed`. From the source checkout:

```sh
PYTHONPATH=src:scripts python scripts/audit_mistral_window_risk.py \
    "$WIKI_STUDY" "$SHAKESPEARE_STUDY" "$LANG_STUDY" "$MISTRAL_ANCHOR" --raw
```

The two pinned quality reports authenticate the ordered chunks, their source
IDs, model and control receipts. With `--raw` the external losses are
recomputed from all 32 raw FP32 score files (8,388,608,000 B combined);
without it the verified per-piece loss receipts are used. HARP uses its
authenticated per-window loss records in both runs. No source text or new
weights required. Percentages in the emitted JSON are rounded to six decimals.
WSL raw-logit replay (`qconfirm.935ocF/window-risk-v1/result.json`) and Mac
receipt replay produced byte-identical JSON, SHA-256
`ff513cfc9a5e95b66382adeff4483ff1ef33e88cf3d4df9d2eb5d3851dc8ac93`.
All 1,093 WSL Python tests passed. The two original primary quality reports
also reproduced byte-for-byte against their original Mac receipts.
