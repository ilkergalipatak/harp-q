# Prospective internal timing gate: authenticated frames vs the paired incumbent

Freeze before drawing new prompts or timing either arm. The profiler's
eight prompts and the sixteen qualification prompts are **not** the new
test panel. No new data or model. Take 16 stratified 16-ID spans from the
existing pinned Granite-tokenized WikiText **train** stream (seed 620431).
Exclude specials and four-grams shared with the original short histories,
past-8 panels, the earlier 16-token prompts **and their entire 32-position
histories**, or any already accepted new span. Keep the two previous
unscored warm-ups; no route, loss, margin or time influences selection.
Use `scripts/granite_workload_freeze.py TRAIN ASSETS PAST_INPUTS NEW_JSON
--context32 SHORT_ORACLE --cert-clock CONTEXT32_ORACLE`. Never replace a
drawn prompt on failure. This is a systems panel, not a language test.

- Start only after both old waves / both budgets pass the frame-certified
  qualification. On the new panel first check the incumbent paired worker
  and the certified one from empty KV, prompt only: every input, greedy ID,
  complete vocabulary score, ordered route, offset, file/H2D byte and stop
  policy must agree. No timing from this qualification. The two policies
  differ only in validation; both read the same paired expert layout.
- Independent clock: same binary in both modes, no GNPHASE, same 2 warm-ups
  and 8 measured requests per wave, batch 1, 16 prompt + 16 self-fed decode
  positions. Tight then wide, zero swap. Four periods A/B/B/A per budget
  (A ordinary paired, B certified paired), reversing wave and scored prompt
  order in odd periods. Each process can see only the current prompt stream,
  necessary weights and its own output. Only B receives the pinned table.
- Recheck every period against its qualified histories. Use the existing
  `clock_panel(...,decode_steps=16)` rule per budget: mean and p95 B/A
  ≤0.90, at least 12/16 prompt-mean wins, one-sided 95% mean-ratio upper
  bound <1 from 5,000 paired prompt bootstrap draws, seed 620420. Two
  temporal repeats; 16 prompt clusters, not 512 independent prompts.
  Report both budgets separately, failures included. Separate process /
  table admission and first token from synchronized warm forward times;
  no end-to-end external latency claim. Gross admission, table bytes, host
  peak and tracked device usage must not be hidden.

Even a pass establishes a **within-HARP-Q** effect of authentication on this
model and hardware. It neither reverses the old paired-layout result nor
establishes superiority to an external engine or a cross-family Q1 claim.

Panel frozen offline on WSL after four successful original-panel scopes.
Source `403c94a`; `context32-v1/cert-clock-v1/panel.json` SHA-256
`1e7590c772916eefb9e53e1de551ba29d9053e756e9d4f5eef864c32efcffdec`.
Mac verified the content hash and independently found no four-gram
overlap with the excluded histories or any earlier accepted new span,
for all 16 prompts. This is an input identity, not a timing result.
Do not redraw.
