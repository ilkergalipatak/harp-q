# Granite: disk-only W4, development protocol

The [fixed-route screen](GRANITE_SIX_PLUS_TWO.md) passed: across the
four scored cells, modeled expert file bytes fell 7.40–7.45%, with no
change in request count (384 scored decode positions per cell). This
is a byte counterfactual, not a measured W4 serving result.

## Frozen language decision (before running the candidate)

Use the archived Granite A and B development panels, 64 independent
windows of 64 targets per panel, identical teacher-forced histories.
Use the enrolled frequency map without refitting it. For both tight
and wide placements, apply W4 to ranks 6 and 7 (zero based) only for
disk-only slots, W8 to ranks 0 and 1, and W6 elsewhere, on each arm's
own live routes, in both expert projections in all 24 blocks. No new
downloads, training, prompt selection, or held-out evaluation.

Use verified group32 expert packets and the existing deterministic
publisher-model GPU evaluation path. Check every ordered route and
depth witness; use the sealed, unchanged dynamic W6/W8 results as the
paired comparator after reproducing both old panels exactly. Compare
also with the separately sealed BF16 loss for the same histories.
Use the existing paired log-loss bootstrap: 16 contiguous blocks of
four windows, 5,000 resamples, seed 620414. Require the one-sided 95%
upper perplexity ratio to be **at most 1.01 against both comparators
in every cell**. Report the two decisions separately, even if only one
fails. Count prediction changes and router top-8 set changes vs the
unchanged dynamic arm. Byte check: for each candidate's own routes,
reset cache per window, price positions 16–63 against the 6+2 W6
file minimum at those same routes, and require at least 5% savings
and identical request count in every cell. Do not use this comparison
to claim physical traffic or latency.

This dense-bank numerical oracle is not a capped serving run. If any
gate fails, stop before clocks or held-out text; do not widen the
margin, change the W4 quota, or retune on these two panels.

## Result: real W4 arithmetic passed the incremental gate, not the absolute gate

Six offline full-model runs on Windows/WSL2 (ext4), physical RTX 4090
GPU 0, driver 610.88, PyTorch 2.7.1+cu126, eager deterministic BF16,
batch one, no swap, 6 GiB host limit. The host peak was 4.5 GiB as
reported by systemd. Tight/wide are **slot policies**, not enforced
serving VRAM caps in this oracle. Both prior dynamic runs reproduced
all loss values, predictions and ordered routes exactly. All 1,536
packet W4 projection weights matched independent BF16-rounded midpoint
reconstruction from the publisher's weights. Each candidate had 4,096
target losses and 98,304 router decisions, witnessed at both projections.

| Development cell | PPL | PPL vs dynamic, point / upper 95% | PPL vs BF16, point / upper 95% | Modeled file saving on own routes | Changed top-1 / changed expert sets |
|---|---:|---:|---:|---:|---:|
| A, tight | 20.8978 | +0.306% / +0.751% | +0.605% / +0.908% | 7.460% | 194 / 7,752 |
| A, wide | 20.8879 | +0.258% / +0.619% | +0.557% / +0.874% | 7.456% | 162 / 7,450 |
| B, tight | 22.1731 | +0.107% / +0.463% | +0.947% / **+1.299%** | 7.468% | 187 / 7,726 |
| B, wide | 22.1667 | +0.078% / +0.451% | +0.917% / **+1.367%** | 7.487% | 191 / 7,270 |

Changes count vs the dynamic W6/W8 control. For the byte column only,
price positions 16–63 of all 64 windows; use the candidate's routes
on both sides of the comparison. Every file request count matched.
These are not NAND or H2D measurements. The static 6+2 comparator's
minimum *file* prefix is W6; a host implementation need not copy every
byte it reads to the GPU. Repeated panels across widths are paired
conditions, not four independent corpora.

Dynamic itself had absolute BF16 upper bounds of +0.737% (A) and
+1.139% (B). The baseline was already outside the B margin; do not
attribute the entire gap to W4. **Stop this candidate**: no serving
clock, held-out expansion, production switch or change to the quota.
Only the fixed-route and incremental-vs-dynamic claims passed in every
cell, along with byte pricing on the candidate's own routes.

WSL study: `progressive-1/flat-control-v1/disk-w4-v1`.
The [hash ledger](evidence/granite-disk-w4.sha256) includes the
prerun protocol archive. Reproduction, with `PYTHONPATH=src:scripts`:

```sh
python scripts/granite_disk_w4_screen.py CONTEXT32 FLAT/compact-v1/native-v1 FLAT/split62-control-v1/prices.json
python scripts/granite_disk_w4_language.py PROGRESSIVE_ROOT PUBLISHER_ASSETS VERIFIED_CRC_SO FRESH_RESULTS
python scripts/audit_granite_disk_w4.py PROGRESSIVE_ROOT RESULTS RECEIPTS_SHA256
```

The GPU command needs the registered UUID, deterministic cuBLAS,
the 6 GiB no-swap transient unit, and an empty output directory.
Mac replay of the sealed raw arrays matched WSL for all counts,
decisions and ratios except the BF16 upper bound for B/tight, which
differed by one FP64 ULP. The fixed-route screen matched byte for byte.
1,368 WSL tests passed without skips; Mac CPU-only checks passed with
platform-specific tests explicitly skipped.
