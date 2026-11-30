# Granite: prompt-only generation on the bounded native engine

The earlier 32-position [layout study](GRANITE_CONTEXT32.md) checked full
scores and ordered routes on genuine greedy histories, but the native
worker received all 32 IDs. Test a separate binary that **does not receive
the continuation**. This is an end-to-end correctness gate, not a clock or
independent language-quality confirmation. Do not replace or rerun ABBA.

* Freeze before running: use only the 16 previously registered prompts
  (two eight-prompt waves, each preceded by the two old unscored warm-ups),
  16 input IDs per request, no early EOS. Same seed-free greedy decoding,
  shared model, routed W6 experts, top-two W8 residuals, GPU KV and lazy
  fixed map. Coalesced extent reader only; test both 224/288 and 384/320
  MiB host/tracked-device caps. No downloads, data selection or tuning.
* Only each wave's prompt-only file is mounted. No oracle, reference
  logits, routes, continuation IDs or computed activations in the worker
  mount. At positions 16–31 feed the lowest-index argmax of the **previous
  native** full-vocabulary row. Keep scores and consumed IDs for auditing;
  the final scores at position 31 are checked, but their argmax is not
  counted as a 17th generated token. No active KV offload.
* Reject missing/extra/invalid prompt IDs, nonfinite logits, a tie broken
  differently from first argmax, nonfresh output, or an unqualified scope.
  For every position audit the input and native choice against actual raw
  scores before comparison to the sealed independent quantized oracle.
  Require exactly 256/256 autonomous continuation IDs, 512/512 full score
  rows and 12,288/12,288 ordered layer choices **at each cap**, under the
  original budget and measured per-request traffic with no new reads.
  Record failures without replacing the prompt or relaxing the threshold.
