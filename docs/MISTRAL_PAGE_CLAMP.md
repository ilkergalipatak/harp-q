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

## Result: prefill choices explain most of this WikiText row's error

All four scopes finished on WSL2 GPU 0, zero swap/OOM. Worker `2b71a6c`;
independent auditor `5286ba8`. Errors below are the **maximum absolute
logit difference from dense64** across 32,000 logits at every position in
the indicated phase. Counts are changed page **sets**, not rank changes.

| WikiText execution | Prefill error | Decode error | Differing sets, prefill / decode | Strict full-row check |
| --- | ---: | ---: | ---: | --- |
| Autonomous (previously sealed) | 0.0303683 | 0.0202856 | 7 / 4 | Fail |
| Same dense bands throughout | 0.00016594 | 0.00010765 | 0 / 0 | Pass, aided |
| Same dense bands in prefill only | 0.00016594 | 0.00010765 | 0 / 0 | Pass, aided |
| Same dense bands in decode only | 0.0303683 | 0.00755990 | 7 / 0 | Fail |

The full clamp reduced the row's worst logit error by **99.45%**; its
maximum relative row-norm error was 9.47e−6 (gate 1e−4). Prefill-only
produced bit-identical **logits** to the full clamp throughout, although
three autonomous decode rankings differed in order within unchanged sets.
On the fully intervened WikiText trajectory the natural proposals differed
from dense64 in set at only (position 8, layer 3), whereas the autonomous
trajectory had 11 differing sets. This is not a separately run single-site
intervention. Conversely, even with all suffix sets forced equal, a divergent
prefill left a **decode** error above 0.003; suffix mask corrections did not
rewind the earlier state. This does not distinguish which KV tensors carry it.

The Shakespeare negative control had exactly the same logit bits as
autonomous execution: prefill/decode maxima 0.00007534 / 0.00001812.
All four interventions retained all dense top-1 IDs. The 8,192 layer-position
decisions across the four workers (2,048 each) were audited against
their own phase, original proposals and queue receipts. Each 48-step
continuation requested 166,812,057,600 file bytes and 182,578,446,336 H2D
bytes; prefill requested 5,902,041,088 and 5,788,270,592 respectively.
Logical file bytes, not NAND counters. No timing use or deployment fix.

Replay from `qconfirm.935ocF/page-clamp-v1`, the archived primary scores
and sealed panels: `scripts/audit_page_clamp.py STUDY LEDGER_SHA CONFIRMATION`.
Mac reproduced [the complete portable report](evidence/mistral-page-clamp.sha256)
byte-for-byte. WSL full suite: 1,112 Python tests passed without skips.
The next [autonomous sentinel replication](MISTRAL_PHYSICAL_SENTINELS.md)
uses neither these rows nor any dense page plan.
