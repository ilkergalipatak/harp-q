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

## Frozen inputs and replay

Registration `396bc8a`. WSL locally verified the original tokenizer files,
train parquet, both past-8 panels and both earlier chronological ID files
before sampling. `granite_workload_freeze.py TRAIN ASSETS PAST_INPUTS OUT
--context32 SHORT_ORACLE_DIR` emitted `input/prompts.json` with SHA-256
`76f45a67fdfb4cce83c68cd7785927107bb7f5039204933bcf7fb34b215eeac6`.
The archive is `progressive-1/native-granite-v1/context32-v1`. Do not
substitute fresh downloads or regenerated prompts with a different digest.

Run `granite_workload_oracle.py ASSETS FIT PROMPTS ORACLE_DIR --context32`
in a separate 6 GiB/no-swap GPU-0 scope; its weights and scores are never
bound into the native process. `granite_context_oracle_audit.py ARCHIVE
ORACLE_SHA` verifies the complete dense score rows, greedy feedback IDs,
two projection masks, routes and all four serialized ID streams. Its I/O
totals are **forecasts**, not physical reads.

Build the two native executables from `96597d0` with explicit CUDA ON,
SM89, G++ 12, Release and `HARPQ_GRANITE_CONTEXT32=ON`. Use
`HARPQ_GRANITE_TIGHT_FULL=ON` only for the 224/288 budget. Default builds
still support the original seven-position protocol. The 25 extra positions
require exactly 1,228,800 additional KV bytes (24 layers × K/V ×
512 BF16 values × 25). The audit charges these before any expert retention.
For each new qualification wave, run `bash scripts/run_granite_layout.sh R
SRC NATIVE_STUDY tight|wide wave32 EXE_SHA stages|extents WAVE ORACLE_SHA`
in the offline WSL environment. It writes a sealed worker receipt; if any
score or route differs, it preserves the report and returns nonzero.

**Dense reference result.** The two unscored warm-ups plus all 16 new
requests completed on GPU 0, 576 full vocabulary rows altogether. Excluding
warm-ups: 256 generated IDs, 512 score rows, 12,288 ordered layer routers
and 196,608 selected projection requests. All 16 greedy continuations
per prompt and both projection masks were checked; independently replayed
Mac and WSL audits had identical bytes. The one-/two-GPU-slot policies
forecast 128,289,472,512 / 109,423,951,872 expert file bytes for the
complete measured requests including prompt processing. These are not
native measurements or latency numbers. [Evidence ledger](evidence/granite-context32.sha256).
