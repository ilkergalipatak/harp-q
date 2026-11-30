# Granite: coalesce selected expert stages without reading unselected bytes

The following protocol was frozen before measurement; the results follow below. The [storage-only
diagnosis](GRANITE_GGUF.md#storage-only-diagnosis) found hundreds of file
opens per token on two old requests. The native Granite worker still opens
and reads each selected stage separately. Test the actual full model: can
we submit one aligned extent per missing expert projection, without paying
for an unnecessary expert, stage or byte?

* Freeze the same 16 requests, maps, arithmetic, rank policy, warm-ups,
  and no-swap/device guards as [the primary](GRANITE_WORKLOAD16.md) and
  [tighter](GRANITE_SECOND_BUDGET.md) experiments. Test frequency retention
  at each budget. Do not tune the maps, select favorable requests or
  change precision. Treat each envelope separately.
* As a feasibility check, replay all physical projection traces to count
  legacy reads (one per missing stage) and proposed reads (one per
  nonempty missing range). Reconstruct the actual file and H2D bytes from
  depth, projection size and prior source first. A count is not latency.
* Opt-in derived layout: consecutive, **unmodified** authenticated stage
  images of one expert projection. On disk miss read only the prefix
  actually needed; on a resident W6 parent read just W8 if requested.
  Cache-hit W6 does no file read. No whole-pack online hash or preloading.
  Original pack remains untouched. Detect missing base, partial or
  malformed frame, dependency mismatch and wrong identity. Only an absent
  complete trailing residual may fall back; never reinterpret partial data
  as clean absence.
* Before clocks, physically verify all prefixes, fallback and corruption
  controls on both projection sizes, then exact full-model scores, routes,
  per-fetch source, requested and actual depth, file/H2D bytes and observed
  I/O counts. Count real opens and successful read calls in **both** arms.
  Separately report peak host and engine allocations including the larger
  aligned buffer. If either arm cannot run under its limit, stop there.
* Clock stage files / extents / extents / stage files at the tighter
  budget first, then at the wider budget, with the same reversal and
  exclusions as the primary. Require mean and p95 B/A ≤0.90, at least
  12/16 prompt mean wins, and prompt-bootstrap upper mean ratio <1.
  No other GPU work during a clock. Report a failed or mixed result.
  This isolates file layout, not routing quality or speed against llama.cpp.

## Offline feasibility and derived input, not an inference result

After registration `f80f6e6`, `granite_extent_forecast.py` first replayed
the full qualification study, then checked every selected projection's
file/H2D byte bill against its required span. For the 48 continuation
positions at each budget (one qualification pass, two legacy warm-ups
excluded), the predicted call counts are:

| Frequency policy, host/engine MiB | Legacy stage reads | Proposed extent reads | Same file bytes | Same H2D bytes |
| --- | ---: | ---: | ---: | ---: |
| 384/320 | 42,126 | 14,368 | 10,277,388,288 | 10,987,732,992 |
| 224/288 | 48,822 | 16,054 | 11,922,997,248 | 11,727,667,200 |

WSL built the optional `*.hqge1` layout from the **local** sealed inventory
and all 6,144 source stage images. No weights were downloaded and no
original was changed. All 1,536 projection extents were reopened and hashed;
1,484,783,616 bytes in total, excluding the compact manifest. Archive
`progressive-1/native-granite-v1/coalesced-v1/bundle/bundle.json`, SHA-256
`2922e8b2fbee4f55f9312b193a688e2c8e2db1a4430ed9f9ed14b2a495da10d3`.
`granite_bundle_stages.py INVENTORY PACK NEW_DIRECTORY` reproduces it. It
requires all four original images when exporting the full research pack
and refuses to replace an existing output.

## Physical qualification

The measured native worker at commit `55e8346` supports both readers in the
same executable per memory envelope. Separate-stage mode opens the original
files; extent mode uses one aligned `O_DIRECT` pread for the missing byte
range in the selected projection. Both read the sealed inventory; neither
scans the whole pack, needs the derived bundle manifest, or fetches
unselected experts during inference. Both check the pinned per-stage digest,
stripe identities, parent chain, payload SHA/CRC and zero padding.
The normal inference flags retain the original layout.

The standalone Linux reader control checked W2/W4/W6/W8 for input and output
projections against the original authenticated files. It verified the W8
suffix's nonzero offset, accepted complete truncated prefixes, and rejected
a missing disk base, a partial last stage, corrupted requested data, an
incorrect retained parent and a different expert's valid file. A corrupt
unrequested W8 suffix did not change W6. The separate disappearing-file
case is distinguished from these controls below.

All **four** qualification arms physically reproduced the forecast table,
including opens, successful preads, bytes and sum of byte offsets for every
token. W6 on-device hits incurred no expert file read. For each arm the
112 measured model score rows, 2,688 ordered layer routes and 43,008
projection fetches matched the quantized reference/replay. Warm-ups were
also checked, but not included in the table.

## Complete-file clock

RTX 4090 GPU 0, driver 610.88, WSL2/ext4, CUDA 12.9, G++ 12, SM89,
batch one. Same four input IDs plus three greedy continuation IDs per
request as in the [workload freeze](GRANITE_WORKLOAD16.md). Each process
warms on the two older requests, then measures eight. Request-local expert
cache and GPU KV reset per request. Report the last three forwards only;
include synchronous score copy and normal projection trace work, exclude
startup. Four ABBA periods, 96 intervals per arm/limit but 16 paired
prompts. These are not long-context or external serving timings.

| Host / engine cap (MiB) | Mean, stages → extents (ms/token) | p95, stages → extents (ms/token) | Upper 95% paired mean ratio | Faster prompt means | Peak timed host / tracked engine (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 224 / 288 | 611.16 → 486.77 (−20.35%) | 640.26 → 506.21 (−20.94%) | 0.7991 | 16/16 | 184.82 / 275.98 |
| 384 / 320 | 553.45 → 438.32 (−20.80%) | 591.89 → 466.56 (−21.17%) | 0.8054 | 16/16 | 245.32 / 305.23 |

Both registered gates passed. Chronological period means (ms/token):
609.65, 484.99, 488.55, 612.66 at the tight cap; 563.00, 439.20,
437.44, 543.89 at the wide cap. This compares **two layouts of the same
frequency-cache engine**. It is not a second comparison to zero cache;
do not add these percentages to the earlier cache gains. The measured
benefit is fewer file operations at unchanged guest-requested expert bytes,
not lower physical NAND traffic or less expert H2D. The engine cap is
tracked device memory, not the full driver footprint.

**Reader failure control after timing.** If an entire projection file
disappeared after W6 was authenticated and retained, the original reader
failed even though it could still execute W6. The new regression first
failed on the measured version; the fix accepts only ENOENT when a verified
prefix is already held. No read occurs then. Without a base it still fails;
a symlink or damaged frame is not treated as a missing residual. Both real
projection fixture controls passed. The corrected binaries were separately
requalified on GPU 0 in four workers covering both budgets and all 16
requests; dense scores, ordered routes, per-fetch trace and range counters
matched the original extent qualifications. The clock table belongs to
the **original complete-file binaries**, not this post-fix rerun.

**Reproduction.** Archive: `progressive-1/native-granite-v1/coalesced-v1`.
The [ledger](evidence/granite-layout.sha256) pins both measured binaries,
24 worker receipts, both corrected binaries, four new qualification receipts
and the failure controls. From the archive, `sha256sum -c` the ledger.
With the sibling frozen workload and reference inputs present,
`PYTHONPATH=src:scripts python scripts/granite_layout_report.py ARCHIVE LEDGER pair`
revalidates all 24 original scopes and their chronological separation. The
independent Mac replay produced the same report hash as WSL. Only execution
on the 4090 supplied latency. Next: repeat the registered clock with the
corrected release, then test independent, longer requests before generalizing.

## Independent clock repeat on the corrected release

Fresh qualifications and ABBA clocks, same seven-position workload and
settings; the corrected executable was used for **both** arms at each
budget. The 24 fresh scopes were non-overlapping on GPU 0. No new text or
quality comparison here: this is a run replication, not a workload replication.

| Host / engine cap (MiB) | Mean, stages → extents (ms/token) | p95, stages → extents (ms/token) | Upper paired mean ratio | Faster prompts | Peak host / tracked engine (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 224 / 288 | 610.84 → 487.51 (−20.19%) | 637.96 → 507.81 (−20.40%) | 0.8011 | 16/16 | 185.25 / 275.98 |
| 384 / 320 | 540.91 → 436.47 (−19.31%) | 581.80 → 466.15 (−19.88%) | 0.8100 | 16/16 | 245.27 / 305.23 |

Both registered clocks passed again. In each corresponding worker the
complete output score file, routes and per-projection trace were byte-identical
to the first study; every logged range was independently replayed. Counts
and bytes remain exactly as in the forecast table above. The original and
repeat must not be pooled as 32 independent prompts. Archive
`progressive-1/native-granite-release-v1/coalesced-v1`; run the same
`granite_layout_report.py ... pair` command with the
[release ledger](evidence/granite-layout-release.sha256). Mac reproduced
WSL's report SHA-256 `57e5af0a767c2b9df24be3aa2d5fc62c44cfdee7836b80d36b491989de6f5ba4`.
The [independent 32-position study](GRANITE_CONTEXT32.md) tests workload
generalization separately.
