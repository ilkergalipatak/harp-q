# Recheck autonomous Mistral streaming on a different systems pair

Register before inspecting any generated continuations. The original
[two-ready throughput](MISTRAL_TWO_READY.md) and [single-request reference](MISTRAL_AUTONOMOUS_GENERATION_PLAN.md)
used row 128 in two sources. Use instead the first previously executed
stratum-0 windows in the [bounded physical cohort](MISTRAL_PHYSICAL_COHORT.md):
WikiText row 1, Shakespeare row 2. Both were already scored under known
histories. No unopened evaluation rows, redrawing, new weights, tokenizer,
training or data downloads. Separate existing sources, not held-out
language-quality evidence. Require the two new 16-ID prompts, and the
two original prompts, to be distinct. Do not send any continuation.

Six fresh isolated WSL GPU-0 scopes only, **after** the eight Granite clocks.
Unchanged worker, checkpoints, selector, kernel, precision, row placement
and micro batch. Independently roll the quantized dense model (4-GiB host)
once per source, then the real file→RAM→GPU worker once per source at
both 2 and 4 GiB, zero swap. All four physical processes start with empty
slots and keep their own GPU KV. A 16-token prompt and ≤16 self-fed
emissions inclusive of EOS, with the same strict full-logit and ranked-page
criteria as the old study. Compare numerics only until the first differing
input; require a complete common generated trajectory including stop,
and bit-identical scores/choices and IDs across host caps. Reconcile each
real prefill/continuation byte bill. Preserve failures and never replace
a prompt. A genuine EOS is a valid end to the request.

At full horizon the four physical runs request at most ~178.8 GB file bytes
total. The two dense controls request up to 32 × 5,396,496,384 B (~172.7 GB).
These are logical guest file bytes, not new disk space or NAND traffic.
Do not collect or claim speed from these scopes. This is neither the closed
2.27-TB quality expansion nor an external Q4 equivalence test. Require a
passing numerical result before considering a separately timed two-request
replication; do not count this as meeting that speed gate.

Audit note, before reading the new physical outputs: the common historical
page-equivalence helper reports both set and order differences, but its
generic boolean checks only the set. Here a pure ordering difference on a
common history also fails the registered **ranked** comparison. Keep the
old row-128 report and its decision unchanged; replay the same six new
receipts with this explicit check, without changing model arithmetic.

### Conditional two-ready replication (before inspecting these continuations)

Use only this same WikiText–Shakespeare pair and the existing paired
worker; do not substitute a row. First require the six isolated scopes
above to pass **including order**, and independent receipt replay. If
either request stops early, record the valid EOS for the isolated study
but do not open this matched 16+16-token throughput replication. If the
gate passes, qualify four new serial/paired scopes, using the same order,
zero-swap host limits, live GPU KV, and within-request bitwise criteria
as the [original protocol](MISTRAL_TWO_READY.md). Bind the new pair to its
own isolated scores, not the original row-128 report. From the same initial
empty state, serial retains its mandatory cache between requests.

Only on exact qualification run eight new counterbalanced periods in one
boot on idle GPU 0. No timing claims from qualifications. Require lower
guest weight-file and H2D totals for paired service and higher aggregate
tokens/s in **both lane orders at both host caps**. Report mean/p95 ongoing
token intervals separately even if worse. Do not pool the earlier pilot
with this pair to manufacture independent requests; this is not a language
quality or an external-engine evaluation.
