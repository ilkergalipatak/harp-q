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

## Result: all eight streamed histories passed; the Q4 comparison depends on the text

All 16 isolated workers finished. WSL2/ext4, RTX 4090 GPU 0, driver 610.88,
batch one, 4 GiB host RAM, no swap or OOM; largest physical-worker cgroup
peak 3,758,309,376 bytes. No new weights and no forced choices. The physical
path and dense64 reference had **zero changed page sets in 16,384
position–layer decisions**, 15 within-set ranking changes, and identical
top-1 choices at **512/512** teacher-forced positions. The largest absolute
logit difference was 0.00053144 (limit 0.003), largest relative row-norm
error 0.00002598 (limit 0.0001). All eight physical 64-target losses also
matched their archived batch64 HARP counterparts within 0.00000312 nat/token.

| Source (4 windows, 256 targets per source) | Physical mean NLL | Q4_K_M mean NLL | Physical relative PPL vs Q4 | Archived dense HARP on the same quartet |
| --- | ---: | ---: | ---: | ---: |
| WikiText | 3.154308 | 3.161946 | −0.7609% | −0.7609% |
| Shakespeare | 2.904711 | 2.879962 | +2.5058% | +2.5058% |

Lower NLL/PPL is better. The Shakespeare quartet exceeds the numerical
1% relative PPL margin **descriptively**; it is not a four-window statistical
test. Its penalty is already present on these same windows in the dense
policy. On this evidence, streaming did not introduce that penalty. The
quartets do not overturn either the 512-window dense study or the earlier
autonomous WikiText row-zero failure. These are scored corpus inputs,
not 512 free-generated tokens. No claim of throughput or total-client VRAM.

Each physical history requested 5,902,041,088 file bytes during prefill
and 81,462,165,504 during continuation. Across eight histories: 698,913,652,736
logical file bytes and 1,506,933,735,424 H2D bytes. Raw NVMe traffic was
not measured. Every position's queue receipts and embedding/base bills were
checked. The portable [eight-row results](evidence/mistral-physical-sentinels.tsv)
contain no text, weights or raw logits.

Worker `7f21177`, auditor `81c66b5`, WSL full suite 1,112 tests passed.
For a complete study run `scripts/audit_physical_sentinels.py STUDY LEDGER_SHA CONFIRMATION`
with `PYTHONPATH=src:scripts`. Mac independently reconstructed the WSL report
byte-for-byte from 16 score archives, 48 scope and result JSON files, sealed
panels and authenticated comparator records. [SHA-256 receipts](evidence/mistral-physical-sentinels.sha256).
Next: the [separately registered free-generation test](MISTRAL_AUTONOMOUS_GENERATION_PLAN.md);
this pilot neither runs it nor supplies its continuations.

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

### Design diagnostic before allocating a larger physical run

The offset table above reports **point estimates**, not the one-sided
decision bound. Before computing subset bounds, fix the following
archive-only question: if physical execution reproduced the dense NLL of
every window exactly, would the proposed 64-window external comparison
be insensitive to the common sampling offset? Examine 64, 128, 256 and
512 windows **per source**, every possible offset in each case. No
physical execution, data acquisition or selection of a favorable offset.
Preserve source order and all 32 original strata. For each subset use
the two original paired NLL block-bootstrap rules: adjacent retained
pairs within strata, and whole original strata (now N/32 observations
each), seed 620300, 10,000 draws, one-sided 95th percentile. Each
window contributes 64 targets. Compare the larger upper PPL change with
+1% against pinned Q4_K_M, for each source separately. Report all
denominators, failing-offset counts and ranges; verify the 512-window
endpoints against the original quality audit. This concerns only the
external margin, not the internal comparators or an independent corpus.
If any offset fails at 64, don't spend 33 TB on the assumption that a
64-row physical run is sure to establish the margin. If every offset
passes, that is a finite-panel observation under exact fidelity, not a
power guarantee or an observed deployment result. Do not choose physical
row IDs from this analysis.

**Result: the 64-window point ranges conceal substantial uncertainty.**
Maximum of the two one-sided upper bounds on relative PPL (%), not the
point loss difference; failure counts are offsets above +1%.

| Windows per source | WikiText: upper-bound range; failures | Shakespeare: upper-bound range; failures |
| ---: | ---: | ---: |
| 64 | −0.065% to +1.706%; 4/8 | −0.560% to +2.244%; 5/8 |
| 128 | −0.108% to +1.353%; 2/4 | −0.083% to +1.576%; 2/4 |
| 256 | +0.314% to +0.517%; 0/2 | +0.497% to +0.857%; 0/2 |
| 512 | +0.271%; 0/1 | +0.529%; 0/1 |

At 64, the retained-pair and whole-stratum groupings coincide (two
windows per original stratum). At 512 the original registered bounds
are recovered. The 256-row result has only two offsets; it is not a
sample-size guarantee. These are enumerated design choices, not
independent trials or statistical power. **Do not launch the 33.29 TB
run on the premise that 64 rows per source will settle noninferiority.**
Keep the already passed full dense two-source result separate from
physical execution and the still-open external latency study. No new
physical window was scored and no GPU time or traffic was measured here.

Reproduction: `scripts/audit_mistral_physical_design.py WIKI_STUDY
LANG_STUDY MISTRAL_ANCHOR` with `PYTHONPATH=src:scripts`; second panel
is under `WIKI_STUDY/second-source-score-v1`. Registered `d8041e8`,
analysis `c3c2a2c`. Uses previously sealed per-window loss records and
input IDs; does not reconstruct external float logits for this screen.

Independent WSL and Mac arithmetic yielded the same decisions for every
offset and the same reported bounds. The JSON files are **not** byte
identical: four floating-point values differ by at most 4.45e−16
percentage points. For the WSL report in `causal-block64-v1/design.json`
the SHA-256 is `ecad543e32a52459e164260cb846b55a8514dcd144d090c8d35e25b4f9f78f54`;
for the Mac report it is `63be8ca47e2d5db0084f28e9ea3457888e09e7d716213c8e8d19ada34867b598`.
