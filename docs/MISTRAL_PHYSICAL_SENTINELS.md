# Does autonomous Mistral streaming reproduce quality away from the diagnostic examples?

Freeze before the first sentinel forward. These are new **physical histories**,
not new corpora or held-out-from-all-analysis texts: the sealed 512-window
panels already have dense HARP and external llama.cpp Q4_K_M quality results.
Take the midpoint of each contiguous quartile, zero-based row 64, 192,
320 and 448, in both WikiText and Shakespeare. Selection uses neither loss,
cutoff margin nor route. No fitting, page hints or oracle-aided fallback.

One fresh dense64 quantized forward and one autonomous physical 16+48
teacher-history forward for each (source,row), in that order. Alternate
which source runs first between quartiles. All workers: same RTX 4090 GPU 0,
4 GiB host RAM, zero swap; reuse existing physical packet/queue/kernel and
sealed model metadata. The sandbox sees the row's 64 inputs only, never
the final target, dense choices, comparator scores or full panel. Eight
physical rows bound the pilot to about 0.65 TB of logical continuation file
reads. This is not a throughput comparison or a second hardware test.

Compare all scores, ranked pages, greedy IDs and actual file/H2D receipts.
Report both (1) strict stream-vs-dense64 tolerance (max absolute ≤0.003,
max relative row norm ≤1e−4, no set/greedy changes) **per row** and (2)
whether physical 64-target NLL is within 1e−4 nat/token of the archived
batch64 HARP score on each row. Report measured physical minus archived
Q4_K_M NLL / descriptive relative PPL separately by source. Four windows
per source are not enough for a publication noninferiority decision.
Do not discard a failing row, pool windows across sources, or transfer the
512-window dense confidence interval to physical execution.

Use the [sealed teacher64 launcher](MISTRAL_TEACHER64.md#reproduction)
with `--sentinel-rows` instead of clamp/capture flags, in a fresh study.
Keep the two model processes in distinct scopes, the original teacher64
row-zero results unchanged, and all logits and packet plans out of Git.

## How much can the choice of four windows change the apparent quality?

Secondary planning check using **only the previously scored dense panels**;
not part of the physical acceptance rule. For an N-window systematic
sample, place one window in each contiguous group of 512/N and vary the
common within-group offset over all possible offsets. Every offset gets
equal weight and every window appears once, so the mean of the offset
mean NLL differences must reproduce the original panel mean. These are
sensitivity ranges for this finite panel, **not** confidence intervals
or independent random replications.

| Corpus | Windows / offset | Offsets | Min to max relative PPL, dense HARP vs Q4 | Offsets above +1% |
| --- | ---: | ---: | ---: | ---: |
| WikiText | 4 | 128 | −5.162% to +6.707% | 45/128 |
| Shakespeare | 4 | 128 | −9.269% to +7.321% | 50/128 |
| WikiText | 64 | 8 | −1.084% to +0.797% | 0/8 |
| Shakespeare | 64 | 8 | −1.824% to +0.928% | 0/8 |

Reproduction: authenticate the original panel and all 16 per-source result
digests with `scripts/audit_qconfirm.py:audited_windows` and the per-source
`QUALITY_PINS` in `scripts/audit_mistral_window_risk.py`. With its returned
windows dictionary `w` in original source order:

```python
delta = np.subtract(w["micro"], w["external"])  # one mean loss per 64-target window
for n in (4, 64):
    by_offset = delta.reshape(n, 512 // n).mean(axis=0)
    assert abs(by_offset.mean() - delta.mean()) < 1e-12
    pct = 100 * np.expm1(by_offset)
    print(n, pct.min(), pct.max(), (pct > 1).sum())
```

**Resource planning, not a launched benchmark.** Under the unchanged
teacher64 worker, prefill plus 48 decode steps requested 87,364,206,592
file bytes per physical row at 4 GiB and 172,714,098,688 at 2 GiB.
At 64 rows × two sources this projects to 11.183 TB and 22.107 TB,
respectively, or 33.290 TB combined. H2D is 24.111 TB per budget.
These count logical payload/file traffic, not disk writes, NAND reads,
or space required to store results. Original bills and scopes are in
[the 64-position study](MISTRAL_TEACHER64.md). A four-row outcome does
not by itself justify either a positive *or* negative full-panel claim.
