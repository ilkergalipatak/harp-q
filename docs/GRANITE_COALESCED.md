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
