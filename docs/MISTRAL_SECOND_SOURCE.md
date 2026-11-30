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
