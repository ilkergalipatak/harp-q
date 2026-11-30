# Granite: does selective I/O still help after the first three decode steps?

Prospective extension, registered before drawing the new prompts or running
the new oracle. This is a systems replication, not a language-quality test.
Do not open a held-out quality split, change the rank policy or download data.

1. First replicate the [seven-position clock](GRANITE_COALESCED.md) from
   scratch with the corrected binaries (59fccfd), the same two physical
   caps, qualifications, ABBA order and gates. Keep the two archives separate.
2. Freeze **16 new 16-token input spans**, one per equal stratum of the
   existing publisher-tokenized WikiText train stream. Seed 620421; visit
   candidate starts in a uniform random permutation per stratum. Exclude
   specials and any four-gram shared with the two old seven-ID histories,
   any earlier short-panel seven-ID history, either 64-window past-8 panel,
   or any previously accepted new prompt. No content, routing or timing
   filter. Use the first 16 IDs of the first two old panel-A rows as unscored
   warm-ups. No substitution if qualification fails.
3. An independent publisher-weight eager quantized oracle on GPU 0 starts
   empty GPU KV for each request and consumes one actual token at a time.
   Append 16 greedy IDs, without EOS truncation. Seal all 32 complete
   vocabulary rows and ordered expert selections, both projection masks,
   inputs and byte identities. The native process only sees token IDs.
4. Compare original stage files to coalesced extents on that **same**
   policy, precision and placement, first 224/288 then 384/320 MiB host /
   tracked engine, zero swap. Qualify every logit bit, ordered route,
   requested/actual prefix, source, exact file/H2D bytes and actual read
   ranges against the independent oracle. Do not time past a failed gate;
   retain the first failure, including its location, even if subsequently fixed.
   The longer KV must be device-resident and charged to the same cap.
5. If both arms qualify, clock ABBA as before: two warm-ups per wave,
   eight measured requests/wave, reverse both waves and measured requests
   on odd periods. Primary outcome: the 16 continuation forwards (indices
   16–31), 512 intervals/arm/budget, **16 prompt clusters**. Require mean
   and p95 ratios ≤0.90, at least 12/16 paired prompt-mean wins, and an
   upper one-sided 95% paired prompt-bootstrap mean ratio <1 (5,000 draws,
   seed 620420). Report both budgets, file calls and bytes, not only wins.
   These are 32-position requests, not production-length contexts.
