# If the same residual pages are read, how much Mistral score error survives?

Registered diagnostic, WSL2 RTX 4090 GPU 0 only. Use the two existing
teacher64 row-zero histories and their authenticated dense64 ranked choices.
This experiment does **not** change HARP-Q's deployment selector or the
failed autonomous WikiText parity result. No new training data or weights.

Run full-history clamps for WikiText and Shakespeare (negative control).
On WikiText also clamp prefill only (positions 0–15) and decode only
(16–63). Fixed run order: WikiText all, Shakespeare all, WikiText prefill,
WikiText decode. All arms use 2 GiB host RAM, no swap, the same streamed
embedding, quantized model, actual GPU KV cache and exact page reader as
the autonomous 16+48 worker. Each clamp sandbox mounts just its own row's
241,664-byte band table, not dense logits, original shards, or panels.
Natural rankings on intervened activations are recorded before the mask is
replaced. They are not the autonomous counterfactual: the old unmodified
physical rerun supplies that control.

Verify physical reads against the applied plan (including selected-page
integrity and per-layer queue receipts) and every one of the 2,048 decisions
per arm. Compare all 64 × 32,000 logits per row, prefill and decode separately,
with both the dense64 control and autonomous packet worker. Use the unchanged
absolute maximum 0.003, relative row error 0.0001, zero greedy differences and
zero changed page sets; flag that the full clamp enforces the last condition
by construction. Report the reduction in maximum error, not an additive
variance decomposition. No quality/speed claim from a reference-assisted
control; gate inputs, actual packet I/O, scores and histories remain physical.

Reproduce in a fresh private study. Use the offline model environment and
the [teacher64 launch settings](MISTRAL_TEACHER64.md#reproduction); first
run `scripts/prepare_page_clamp.py "$WIKI/teacher64-v1" "$STUDY"`, then
append `--page-clamp` to the teacher64 launch command. The two raw tables are
recovered from previously verified dense scores, checked against their own
SHA-256s and bound to the worker's exact 64 input IDs.
