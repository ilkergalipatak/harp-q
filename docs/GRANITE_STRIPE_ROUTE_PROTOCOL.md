# S2: whole experts versus paired input stripes at the same optional payload

Before looking at new outcomes: Granite layer 0 only, eight real experts and their
unchanged BF16 router weights per token. Use the existing A/B development captures,
eight 64-position histories each. No new model, text or holdout; no Mistral policy
transfer. All arms share group32 RTN weights and the same underlying HQRG3201 files.

- A: static W6. B: W8 on the router's first two experts, W6 on the rest.
- C: W8 on half the rows of each of the first four experts, W6 elsewhere. Before
  using any input/label, rank stripes by summed squared W8−W6 weight difference
  (float64). For the input projection pick two of four *pairs* (gate stripe i and
  up stripe i+4); for output pick four of eight stripes. Break ties by row ordinal.
  No BF16 originals, target text or current hidden state in this selector.
- B/C each request 786,432 optional body bytes per position before cache. Include
  storage framing, index and (C only) the 64-byte static selection table separately.
  W6 uses fewer bits by design; never call all three equal-traffic.
- GPU arithmetic screen on all 1,024 positions: reproduce the sealed per-expert
  low/high BF16 outputs bitwise before accepting C. Compare the sum of squared
  differences to the captured original-BF16 experts on the **same** inputs/routes,
  using a common rank-order FP64 weighted sum for the metric, not new language
  scores. Report each window. Promote this weight-only rule only if C reduces
  SSE by at least 5% vs B in **both** panels and improves at least 6/8 windows
  in each. No refitting on these two panels. No full Granite language run on a fail.
- Regardless of screen direction, do a bounded physical check: separate A/B/C,
  window 0 positions 32 and 63 in each panel, one token at a time. Reset cache
  between panels. 10 MiB compact-weight GPU byte-LRU, all three may use the full
  cache, no retained host weights. Coalesce consecutive missing stripes for
  **every** arm. Verify source, actual preadv ranges, receipts, H2D and each
  width-one mixture's raw hash against a separate dense-endpoint reference.
  Record allocator peaks separately from the logical cache; no TTFT/p95
  or capacity-constrained full-model performance claims from four tokens.
