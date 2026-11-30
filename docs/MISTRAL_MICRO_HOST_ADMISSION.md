# Eight-page Mistral: can the quality-qualified implementation actually enter 2 GiB?

Prospective diagnostic, not a race. The earlier [small allocator pilot](MISTRAL_SMALL_BANDS.md)
used **4 GiB** host memory. On the first eight-page process its 2,123,366,400 B
RAM arena alone left less than 24 MiB of a 2 GiB envelope for everything else.
Test the same frozen model, not a smaller model or a different precision.
No new download or held-out outcomes used to set these quotas.

* Four fresh no-swap scopes on WSL2 GPU 0: 2/4/4/2 GiB. At both envelopes
  keep 1,008 MiB eligible GPU slots, 1,728 MiB **PyTorch** ceiling,
  row-streamed embeddings and the exact same mandatory prefix table and
  selected 59 eight-page bands per up projection. Use 384 MiB eligible
  host slots at 2 GiB (historical tight host pool); at 4 GiB retain the
  previous 2,048 MiB. No CPU down-product, speculative scan or cached KV on SSD.
* Reuse the two previously archived 12-ID real histories, with all 224
  projections at every position, reset KV and tags between requests.
  Reverse request order in the second exposure to each cap. Only source
  receipts and per-layer choices may drive demand; never mount old results,
  original BF16 projections or dense oracle into the worker.
* Count actual file and H2D weight bytes (including embedding row), mandatory
  source tiers, and guest process read-byte deltas separately. Compare full
  logits and per-layer selected pages to both the sealed earlier physical
  outputs and independent quantized dense references. Recompute the
  expected cold/warm bill from the actual slot geometry. Require complete
  parity, distinct scope receipts, no OOM and reported peaks under each
  applicable cap on **both** repeats before calling that host envelope
  admitted. Preserve incomplete, failed or killed attempts; never count
  a missing receipt as proof of OOM or success.
* This is **not** a cold launch benchmark, statistical throughput comparison
  or proof of 2,560 MiB total client GPU residence. CUDA context, outside
  allocator and driver allocations are not capped by a torch fraction.
  Native Linux with a whole-client witness remains necessary for the
  two-budget external latency decision.
