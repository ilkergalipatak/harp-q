# Granite: coalesce selected expert stages without reading unselected bytes

Prospective engineering ablation, not a result. The [storage-only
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

There is **no coalesced native decoder timing yet**. Next: implement the
opt-in direct reader and actual call counters, qualify fallback and corruption,
then run the frozen full-model protocol above.
