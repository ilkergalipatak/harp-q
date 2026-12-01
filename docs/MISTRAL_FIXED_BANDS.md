# Mistral: a physically resident calibrated control

## Prospective protocol

Use only the previous physical slice's eight distinct 64-position histories;
no redraw, external expansion, new weights or outcome-driven row exclusion.
The dynamic comparator is the sealed quality-slice-v1 result
`ef10856fe2f2d40ce0847f67766767ac80244c2cca30ec0b4461ac0096686146`.
This is a mechanism/quality study, **not** online decode timing.

On WSL RTX 4090 GPU 0 run fixed calibration bands in the same packed
32-layer, 16+48 teacher replay. Give the 924 calibrated pages votes
924 through 1; sum per eight adjacent physical pages. Take the 59
highest bands, ascending physical ID on ties. Do not consult the test
activation or target to select optional pages. Mandatory reads, KV and
arithmetic remain unchanged. At 4 GiB run all eight fixed controls with
a fresh read for every request. Then at 2 and 4 GiB run all eight using
the existing one-bundle compressed GPU scratch; no optional RAM store,
no additional GPU pool. A cold miss must read and verify 472 pages
against the current parent and enqueue the copy before publishing a hit.

Check every chosen page against the original authenticated calibration.
Require identical logits (bits) and page order between physical reload
and retain at both caps and absolute row NLL difference at most 0.0001
from the archived dense fixed policy. Compare with the **actual** dynamic
scores and traffic per history and source: arithmetic mean paired NLL,
relative PPL and window wins. Count adjacent identical dynamic page sets
within a layer before interpreting the one-slot comparison. A partial
overlap is not a hit. Check each actual queue receipt and byte count:
reload 8,872,001,536 file / 8,758,231,040 H2D bytes per history; retain
4,974,444,544 / 4,860,674,048 with exactly 32 cold loads and 2,016 hits.
24 scopes, 150,567,124,992 total expected file bytes. Report failures;
no general model-quality, SSD media-counter, total-VRAM or speed claim.

## How to reproduce

Use a fresh study directory for each policy, each with the same tracked
source, authenticated `rows.sha` and `leaf-queue.so` as the dynamic
study. The previous launcher, isolation, CUDA mask and CPU settings
are specified in [layer replay](MISTRAL_LAYER_REPLAY.md). Append
`--layer-replay --quality-first-slice "$ROOT/layer-eight-v2/result.json"
--physical-fixed-bands reload`, then substitute `retain` in a new study.
Collect each arm's sorted per-scope result/start/end ledger, as in the
[registered physical cohort](MISTRAL_PHYSICAL_COHORT.md). With
`PYTHONPATH=src:scripts` and both arms below `$STUDY`:

```sh
python scripts/audit_mistral_fixed_bands.py "$ROOT" "$STUDY" "$LANG_STUDY" "$RELOAD_SHA" "$RETAIN_SHA"
python scripts/mistral_fixed_cache_curve.py "$ROOT" "$STUDY" "$LANG_STUDY" "$FIXED_RESULT_SHA"
```

The second command is a secondary **counterfactual**, not a measured
endpoint. It replays the same actual page requests as eight-page cache
units. Each needed band is protected before eviction; a full pool evicts
least-recently used bands, smaller physical ID first on ties. Two orders:
all 64 positions in a layer before moving on, or the real 16-position
layerwise prompt followed by 48 token-major traversals. Only the first
order was physically run in this study. Both policies receive the same
optional capacity, tagged by layer, in each cell. Counts exclude mandatory
weights, metadata, embedding rows, KV and DMA bookkeeping. They are not
predictions of full-model latency or wall power.

### What an optional cache could actually save in single-request decoding

There is an independent measured denominator. In the previous
[prompt-only, free-generation study](MISTRAL_AUTONOMOUS_GENERATION_PLAN.md),
the 30 subsequent forwards per cap (two real requests, not 30 prompts)
each transferred **61,865,984 optional bytes** from file and over H2D.
At 2/4 GiB RAM the total file bytes per forward were
3,475,251,200 / 1,697,128,448; total H2D was 3,803,717,632 at either
cap. Thus, with mandatory traffic unchanged, even eliminating *every*
optional transfer could remove at most **1.78% / 3.65% of file bytes
and 1.63% of H2D bytes** in those workloads. This is a traffic ceiling,
not a latency ceiling: little-byte random reads may still cost time.
These 60 forwards were rechecked against the previous sealed
`free16-v1/verified.json` and per-scope receipts; not rerun or pooled
with the eight fixed-history quality rows.

## Result: dynamic quality gain, fixed traffic win

All 24 new scopes finished on WSL2/ext4 RTX 4090 GPU 0, driver 610.88,
with zero swap. At each host cap, the 64 × 32,000 FP32 score bits
and 64 × 32 ordered page lists for every resident history matched its
physical reload control. All choices matched the independent calibration
vote, and the worst deviation from archived dense fixed loss was
0.00000484 nat/token. Four windows per source; two caps do not double
that sample. Relative PPL is `exp(mean(dynamic NLL − fixed NLL)) − 1`.

| Source | Dynamic vs physical fixed PPL | Dynamic window wins |
| --- | ---: | ---: |
| WikiText | −0.392% | 2/4 |
| Shakespeare | −1.510% | 3/4 |

| Physical mode, per 64-position history | File bytes | H2D payload bytes |
| --- | ---: | ---: |
| Previous dynamic, or new fixed with forced reload | 8,872,001,536 | 8,758,231,040 |
| New fixed, existing slot retained | 4,974,444,544 | 4,860,674,048 |

The fixed resident control saved **3,897,556,992 bytes per history** in
each direction (43.93% of file, 44.50% of H2D). It kept only 472 pages
in the existing 1,933,312-byte buffer: 32 verified cold bundle reads,
2,016 subsequent hits. Each of the 24 Linux process read-byte counters
equaled the corresponding requested file payload. H2D counts bytes
submitted for actual copies, not hardware PCIe counters. Torch peak
reserved was 843,055,104 bytes in every scope, not whole-client VRAM.
**No latency measurement.** The closed external Q4 quality gate does
not change; this comparison measures an internal quality/I/O trade-off.

### Secondary: page reuse is not the same as whole-bundle reuse

None of the 16,128 adjacent within-layer dynamic pairs had identical
sets, but **50.60%** of selected pages recurred. Here is the trace-only
mean *optional miss payload* per history in MiB (eight distinct rows).
Both dynamic and fixed use whole eight-page bands, not whole bundles.

| Optional space | Dynamic layer-major | Fixed layer-major | Dynamic online order | Fixed online order |
| ---: | ---: | ---: | ---: | ---: |
| 1.844 MiB | 1,895.3 | 59 | 3,346.8 | 2,891 |
| 14 MiB | 390.8 | 59 | 3,104.8 | 2,891 |
| 59 MiB | 390.8 | 59 | 1,681.0 | 59 |
| 118 MiB | 390.8 | 59 | 1,236.4 | 59 |

The token-major lookup must survive 31 other layers. The 59-MiB column
budget can fit one fixed bundle for *each* layer, unlike the measured
1.844-MiB slot. No simulated bytes in this table are SSD measurements.
Given the independent live-traffic ceiling above, the next high-value
test is sharing a mandatory packet across **two ready, independent
requests** before eviction. Keep KV separate; never use future IDs.
Compare with two serial real generations at the same caps, first
requiring score/rank equality for each request; measure per-request
latency and aggregate throughput separately. Batch-two results would
not establish a batch-one win.

WSL worker `7f66268`, protocol `879153e`, primary auditor `1c4217c`,
cache-order analysis `b81babd`. Mac independently verified all raw
archived logits, selected pages and decisions: seven derived floats
differed by at most 4.45e−16; the cache-curve report was byte-identical.
WSL: all 1,165 regression tests passed. Mac: 1,165 cases, 30 explicit
platform skips; 13 native tests executed and 20 platform skips.
See [artifact SHA-256s](evidence/mistral-fixed-bands.sha256). Neither
weights nor the raw output archives are tracked in Git.
