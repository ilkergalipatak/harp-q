# Actual Mistral MC1 decode on matched target histories

Qualification, before scoring: take row **7** (first row of the sealed
physical 32/source roster) of WikiText then Shakespeare. No fit, redraw
or model download. Start an independent physical worker for each, same
WSL2 RTX 4090 GPU 0, 2 GiB host / zero swap and 1,728 MiB CUDA
allocator limit. Keep the natural dynamic single-slot selector, down MC1
pack, original cgroup, model and kernels. No forced page, rank, oracle
or future target in a routing decision. Score 16 positions from a
single prefill, then **48 single-token CUDA forwards** appending to
the same device KV. Feed only source IDs 0–63; ID 64 is scoring only.

Require bit-identical first-16 physical logits and every ordered page
against that prompt's own previous short worker. For every decode step
verify exact input, full graph, KV length/device, selected extents,
completed reads and corresponding file/H2D charge. Compare with an
actual Q4_K_M control, 33/33 layers on GPU, with the same 16+48
history and reset between requests; reverse request order in fresh
processes. Its prefill must reproduce the earlier 16-wide Q4 control.
Report paired NLL for positions 1–16 and 17–64 separately and the
distance to both archived dense references on identical targets.
Two prompts qualify the measurement; they cannot establish a corpus
quality margin, free-running agreement or an equal-memory speed win.

### Frozen expansion (before reading either sentinel's NLL)

Only if both instrumentation sentinels qualify, retain them as the
first pair and complete the other 31 rows per source from the sealed
short deployment panel: row `16*j+7`, j=0…31. No substitutions, repeated
sampling until success, or interim decisions. The primary endpoint is
**decode only**, 32 rows × 48 positions × two sources (3,072 targets);
the 1,024 prefill targets are an identity control, not pooled in the
endpoint. Use the earlier eight groups of four rows and the same
registered paired bootstrap: eight blocks, PCG64 1607, 50,000 draws,
linear one-sided 95th percentile. Require upper ΔNLL ≤ ln(1.01) on
**both** sources; zero is the superiority boundary, not the margin.
These are streaming measurements on previously used text, not unseen
corpora. Report host/GPU charge, file, H2D and read extents per decode.
Keep the costly jobs serial, isolated and bounded to WSL GPU 0. No new
assets, multi-GPU, public benchmark, or latency clock.

### Final decision: streaming verified; neither source meets the quality margin

All **64 requests** completed on RTX 4090 GPU 0 under WSL2/ext4. The
primary comparison is HARP MC1 minus llama.cpp Q4_K_M, with identical
16-token prefills and 48 single-token, source-fed forwards per request.
Both Q4 run orders agreed bit-for-bit. A positive PPL difference is worse
for HARP. The one-sided upper bound must be **at most +1% on each source**.

| Decode only (1,536 targets/source) | Mean NLL HARP / Q4 | Relative PPL | Registered 95% upper | Prompts with lower HARP NLL |
|---|---:|---:|---:|---:|
| WikiText | 2.526354 / 2.511023 | +1.545% | +3.070% | 10/32 |
| Shakespeare | 2.647596 / 2.644580 | +0.302% | +1.974% | 12/32 |

**Do not advance this version on the external decode-quality criterion.**
The two favorable sentinels below did not predict the full-panel result.
The Shakespeare point estimate is inside the margin but its bound is not;
failure to establish noninferiority is not proof that the population loss
exceeds +1%. These are reused texts, not a document-held-out publication test.

The paired shape diagnostic distinguishes weights/policy from execution
shape without changing the primary decision. On the same suffixes, the
dense HARP−dense Q4 mean ΔNLL was +0.015723 / +0.000765 (Wiki/play).
Streamed HARP−dense HARP was −0.000011 / −0.000023. Incremental
Q4−dense Q4 was +0.000381 / −0.002274. Subtracting the last term gives
the observed HARP−Q4 differences (+0.015331 / +0.003016). The WikiText
gap was already present in the dense control. This comparison does not
identify a particular faulty matrix or establish that every token is
insensitive to execution shape. Enumerating all eight-block resamples
gave upper PPL +3.051% / +1.996%, confirming the same decision.

Over the **3,072 actual decode steps**, all 64 KV tensors remained on
GPU; HARP requested 3,475,251,200 weight-file B and 3,803,717,632 H2D B
per step. All per-layer selected-run counts reconciled (3,855,241
completed ranges). Linux process read accounting differed only once,
by +69,632 B. The highest HARP cgroup peak was 2,055,331,840 B under
2 GiB/no swap. Torch reserved 1,742,733,312 B, not total client VRAM.
Q4 had 33/33 layers resident and is a **quality** comparator, not a
matched-memory latency baseline. No free-generation or speed claim.

Mac replayed the full primary WSL report from authenticated raw data.
The second likelihood method on **both** systems checked all 4,096
paired positions (prefill included only for integrity); its maximum
discrepancy was 8.89e−15 nat or less. See the
[receipt hashes](evidence/mistral-mc1-decode-history.sha256).
The [112-band development test](MISTRAL_MC1_DOWN_BANDS.md) is separate:
it compares against full MC1 on training-split windows, not against Q4.
Even a pass there cannot overturn this result. Diagnose dense quality
on development inputs; do not use these test histories to tune weights.

### Qualification result (two prompts, not the expanded endpoint)

On WSL2/ext4 GPU 0 (RTX 4090, driver 610.88, PyTorch 2.7.1+cu126,
batch 1, eight CPU threads) both workers reproduced their archived
prefill: all FP32 scores, ordered pages, and logical I/O. At each
decode position the worker checked that all 64 K/V tensors were still
on CUDA, the cache object was unchanged and every tensor had shape
`(1,8,position,128)`. KV length grew from 16 to 64 by ones. All
1,568 fused down calls per worker and all 96 independent single-step
traffic forecasts reconciled; no swaps or OOM. Q4 used 33/33 GPU
layers with the same histories. Its two orders gave identical FP32
scores, and the first 16 positions matched the earlier Q4 outputs
bit for bit. No warm-up/latency claim.

| Source row 7 | HARP−Q4 prefill PPL | HARP−Q4 decode PPL | Decode NLL (HARP / Q4) | Selected-leaf read extents over 48 steps |
|---|---:|---:|---:|---:|
| WikiText | +12.55% | −2.19% | 2.28223 / 2.30437 | 59,260 (1,121–1,374/step) |
| Shakespeare | −25.20% | −2.13% | 3.70110 / 3.72266 | 61,126 (1,179–1,376/step) |

Both trajectories used exactly **3,475,251,200 file bytes** and
**3,803,717,632 H2D bytes per decode step**. Of the file bytes,
3,413,377,024 (98.22%) were other scheduled projection payloads,
61,865,984 were selected up-residual pages, and 8,192 the embedding row.
This is not the physical drive's NAND counter. Per step 101 projection
acquisitions came from GPU, 30 from host and 93 from disk; the separate
one-bundle residual slot missed in all 32 layers. Zero residual hits
does **not** mean the runtime bypassed the other caches. Both workers
reserved 1,742,733,312 bytes in PyTorch, not a whole-client VRAM cap.

The largest per-target decode NLL difference between the HARP stream
and its own 64-wide dense reference was 0.0000303 / 0.0000438 nat
(WikiText/Shakespeare); Q4's incremental vs 64-wide maxima were
0.35534 / 0.21515 nat. These observations motivate matching execution
shapes; they do not establish which Q4 arithmetic implementation is
more accurate. Mac replayed the authenticated raw logits, choices and
all step receipts (maximum floating discrepancy from WSL 2.67e−15).
Do not pool these two prompts to claim noninferiority.

An earlier engineering attempt in `history64-v1` exited before publishing
a result because the old free-generation validator accepted at most four
forwards. It is excluded and preserved. The registered two prompts and
numerics did not change. In `history64-v2` the separate teacher check
requires exactly 49 complete forwards rather than relaxing the old guard.

### Reproduction and live panel

The WSL root is `quarters-v1/deployment32-v1` (see the [parent
study](MISTRAL_MC1_DEPLOYMENT32.md)). `history64-v2/physical-q4.tgz`
contains the raw scores and packet receipts for weight-free replay; use
`audit_mc1_decode_history.py WORK DEP LONG PREVIOUS CONFIRM QUAL MID LEDGER_SHA`.
The 62 additional requests run serially in `history64-panel-v2`
with the same native GPU worker and external executable. The launcher
re-audits the two sentinels before admitting another job. Use
`supervisor.pid` **with a process check**, `physical.log` and actual
scope records; do not restart on a missing heartbeat. Only the final
audited `verified.json` contains the panel decision. Expanded audit
adds `--panel SENTINEL_REPORT_SHA OVERLAY_SHA`; source and evidence
[fingerprints](evidence/mistral-mc1-decode-history.sha256).

The detached `history64-panel-v1` preflight timed out querying the
Windows GPU from WSL; no model score was produced. Preserve its failed
admission receipt. Revision v2 uses the identical overlay, same order
and checks, with a foreground SSH/WSL session kept open. The 1,420-test
suite had no failures on either platform (WSL: one explicit skip;
Mac: 33); native Mac CPU checks also passed.

For final cross-platform replay put the authenticated two-sentinel
raw tree and its WSL `verified.json` at `DEP/history64-v2`. The portable
auditor re-derives both rows from raw outputs; it allows 1e−12 absolute
round-off only between already verified floating summaries. Types,
discrete fields, source hashes, FP32 bit checks and all packet/KV
checks remain exact. The completed WSL job used the frozen overlay.

**Partial replay cache, not a quality result.** The first 48 *additional*
workers (rows 23 through 391, both sources; excludes the two row-7
sentinels) are already on Mac in `build/mc1-history-panel-replay-v2/`.
Their 192 regular files contain only per-worker JSON and score/choice
archives. The final WSL ledger authenticated these files; the remaining
14 workers and Q4 controls were transferred separately for the full
Mac replay. The partial replay alone is not the final audit.

Against their earlier physical short runs, all 24,576,000 prefill FP32 score
bit patterns and all 11,599,872 ordered page IDs matched. On the same
48 workers, WSL and Mac independently verified 2,304 decode steps. The
number of contiguous runs in the chosen pages matched the recorded
completed reads (2,892,686 in total); this is a per-layer count check,
not an independent syscall trace of every file offset. KV lengths grew
from 17 to 64.
Each step was charged 3,475,251,200 file bytes and 3,803,717,632 H2D bytes.
The worker's Linux `/proc/self/io:read_bytes` delta equaled the file charge
on 2,303 steps; on the remaining step it was 69,632 bytes higher (WikiText
row 87, KV length 17). Its cause is not identified. Neither value is a
Windows physical-drive counter. No suffix losses or clocks were used for
this check; no changes to the experiment or its stopping rule.

### Independent check of the likelihood calculation

The portable replay above uses the same loss implementation as the WSL
primary audit. For a second arithmetic path, run:

```sh
PYTHONPATH=src:scripts python scripts/check_mc1_raw_likelihood.py \
  "$WORK" "$VERIFIED_SHA" "$CONFIRM" --sentinel "$DEP/history64-v2"
```

The input digest must be the digest of the final `verified.json`, **not**
the receipts-ledger digest. For the published two-prompt qualification,
use its directory and report digest and omit `--sentinel`. No model or
GPU is needed. The checker verifies both Q4 order artifacts against their
recorded hashes, including their input IDs. It shifts the label by one
position, subtracts its logit from every vocabulary entry and sums the
log-mass in a balanced `logaddexp` tree. It checks every paired position
and the two engines' separate span means within 1e−12 nat. On the full
panel it recomputes the same frozen bootstrap from whole-block counts,
interpolates the sorted draws and requires identical pass/fail decisions.
This is a numerical witness, not an additional statistical test.

On the two published prompts, all 128 paired positions (96 decode)
agreed; max deviation was 3.56e−15 nat or less on both Mac and WSL.
These prompts alone do not produce a panel bound. The WSL CPU worker
in `deployment32-v1/raw-odds-v1` completed and published `full.json`
after checking the entire sealed report.
For Mac replay, the verified first 48 workers above are followed by
`history-replay-transfer-v1/tail-14.tar`. Once the WSL arithmetic check
passes, `raw-odds-v1/delta.tar` contains the final report, ledger and Q4
raw controls. Its reverse-order logit files may be tar hard links to
their matching forward file: both original runs have already been
authenticated separately. The full original WSL replay remains intact.

### Paired execution-shape sensitivity (secondary, not an admission rule)

Before examining the expanded physical decode losses, use the same
32 rows per source and positions 17–64 in their already sealed dense
64-wide HARP and Q4 controls. Report the mean and the one-sided 95th
percentile from all eight-block resamples, using the same blocks of four
prompts and linear interpolation on the repeated, ordered sample. Check
the implementation first against the independently reported exact
percentiles for the old 16-wide panel. This removes finite-draw noise,
not uncertainty about the eight observed groups. No weights or new runs.

Only on a **complete, authenticated** matched-history report, decompose
each row's streamed-minus-incremental-Q4 mean into (dense HARP − dense
Q4) + (streamed HARP − dense HARP) − (incremental Q4 − dense Q4) on the
same suffix. Report source means and the exact percentile of the
**paired differences**, not a sum of marginal percentiles. The primary
decision is still the frozen 50,000-draw bootstrap on actual incremental
scores, even if these secondary calculations disagree.

**Reference result, not the streamed decode verdict.** In the old short
panel the implementation recovered −1.3574%/+1.5509% upper bounds, as
previously published in the [32-prompt study](MISTRAL_MC1_DEPLOYMENT32.md).
For the same 32 prompts/source, take **only the final 48 targets** of
the two archived dense 64-wide evaluations (1,536 targets/source):

| Dense HARP vs dense Q4, suffix only | Mean relative PPL | Exact bootstrap upper relative PPL |
|---|---:|---:|
| WikiText | +1.5847% | +3.0194% |
| Shakespeare | +0.0765% | +1.8751% |

Neither reference upper bound falls within +1%. This is not evidence
that streaming fails: both execution shapes differ from this reference.
Do not pool sources or reinterpret a failed bound as proof of a loss
above the margin. The heads, labels and score spans are unchanged.
The calculation groups rows in original order, then weights 6,435 block
multisets by multiplicity (16,777,216 ordered draws). It interpolates at
0.95 × (N−1), the [linear quantile convention](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html#notes);
it does not apply an unweighted quantile to the multiset list.

Run `scripts/audit_mc1_history_shape.py SHORT_VERIFIED LONG_REFERENCE_DIR`
with `PYTHONPATH=src:scripts` to reproduce this reference without the
live experiment. With `--history FINAL_VERIFIED SHA256` it additionally
requires all 64 completed physical rows, recomputes their frozen quality
decision and checks each shape attribution. It rejects the two qualified
sentinels alone. On WSL use the **version-matched** package in
`deployment32-v1/history-shape-v2` (v1 mixed an older replay helper
with the newer script and exited on import before scoring).
The 48 floating fields of the Mac and WSL baseline reports agreed to
2.23e−16 absolute; see [evidence](evidence/mistral-mc1-decode-history.sha256).
The one-shot WSL CPU worker published `history-shape-v2/final.json`
after the original panel sealed; Mac independently reproduced the decomposition.

### Which WikiText articles do these histories cover?

The 32 selected WikiText histories cover **27 articles**, and every one
also occurs among the remaining 480 histories of the earlier panel. None of
the 32 histories or their 48-target suffixes crosses an article boundary.
The eight bootstrap groups are not eight disjoint sets of articles:
article 23 occurs in groups 2 and 3, and article 38 in groups 5 and 6
(all indices zero-based). The frozen quality rule is unchanged; its
interval is conditional on this panel, not an estimate for unseen articles.

The 512-window panel covers **59 of 60** articles; four windows straddle
boundaries. Its sole untouched article is 46, with token interval
`[284917, 286845)`. The earlier QLang panel's WikiText row 54 occupies
`[285268, 285333)`, entirely within it. A separate WSL check matched
all 64 prior rows to the same raw source and authenticated the prior seal
against the 512-window freeze. Together the two panels have therefore
already touched **all 60 articles in this test file**. A new offset could
still give disjoint tokens, but cannot give a new article relative to
these evaluations. For an article-held-out publication test, freeze
documents outside this file before tuning or scoring. This finding says
nothing about model pretraining or the document boundaries of Shakespeare.

The outcome-blind WSL worker used no GPU, weights or logits. It verified
the [pinned raw test file](https://huggingface.co/datasets/Salesforce/wikitext/commit/8aaa8b27d493dba10b8553290236799e6dc57829),
all four tokenizer files and every ID of all 512 windows. It identified
60 distinct top-level headings flanked by blank rows, consistent with the
[publishers' count](https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset/).
Two equation fragments resemble headings but lack the blank-line boundaries.
For each heading, re-encoding the preceding raw text gave exactly the same
token cut as the full text's character offsets. Mac reproduced the WSL
summary byte-for-byte and independently intersected the document and
window intervals. No text, titles or scores are needed for geometry replay:

```sh
PYTHONPATH=src python scripts/audit_mc1_wiki_documents.py audit \
  docs/evidence/mistral-mc1-wikitext-boundaries.json \
  2a5601853e4c0757a5a23b9cbfb2a2da3e06edc82c4059e53016e724b86b5cd7 \
  "$CONFIRM/panels/seal.json"
```
