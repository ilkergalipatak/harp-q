# Can one demand read serve both projections of the same routed expert?

Offline feasibility, not a new quality panel, storage build or speed test.
Use the four already-qualified context32 extent workers (two waves for each
budget), all 16 requests, both prefill and 16 continuation positions. Exclude
the two warm-ups per worker. Keep rank policy, tier hits and byte bills fixed.

Proposed physical order per expert: input stage 0, output stage 0, input
stage 1, output stage 1, and so on. On disk miss W6/W8 needs one prefix;
on W6 residence an optional W8 refinement needs just the paired suffix.
No read is needed for a full file hit. Each component is already 4 KiB
aligned. This is a prospective *new derived layout*, not a reinterpretation
of the existing separate projection extents.

Require exact layer, selected expert ID, requested/actual depth and tier
agreement on both sides for every routed occurrence. Validate every file/H2D
bill from its original frame geometry; reconcile decode opens/reads and
file/H2D totals to the sealed physical qualification. If any mismatch occurs,
reject this uniform pairing rule. Report whole-request and decode-only call
counts, same bytes and maximum one-expert read. If retaining the current
all-inputs-before-outputs schedule, report the largest combined framed
output bytes deferred in a single layer. That's staging demand under one
implementation choice, not measured RSS or a proof of admission.

Only advance if both budgets save at least 25% of decode reads without extra
bytes or unselected experts. Next gate would be physical integrity/fallback,
memory and full score/route parity under both original caps. No throughput
claim until a separately counterbalanced physical comparison.

## Screen result: half the demand reads, no traffic saving

All 98,304 measured routed expert occurrences **per budget** (16 requests
× 32 positions × 24 layers × 8 experts; 196,608 projection records) followed the two-sided
rule. Both projections' selected IDs matched the real router and only its top two used
W8. Decode counts below cover 16 continuation positions per request.

| Host / tracked GPU | Observed projection reads | Projected paired reads | Unchanged guest file / H2D bytes |
| --- | ---: | ---: | ---: |
| 224 / 288 MiB | 85,134 | 42,567 | 63,414,829,056 / 62,556,930,048 |
| 384 / 320 MiB | 74,810 | 37,405 | 53,362,753,536 / 58,532,659,200 |

Across prompt **and** decode the corresponding call counts are 172,116 →
86,058 and 152,634 → 76,317. A full expert can require 1,933,312 framed
bytes per paired read. Keeping the existing input-before-output order
would defer up to 4,521,984 output bytes in a layer. In both tight
qualification processes the recorded cgroup peak already equalled
234,881,024 B (no OOM). Neither unused/reclaimable memory nor successful
admission of a larger buffer follows from that reading. Do not simply
add the deferred bank to the narrow worker without measuring it.

Replay: `PYTHONPATH=src:scripts python scripts/granite_expert_pair.py
CONTEXT32/compact-v1`. Frozen screen `2a00d48`. This calculation reads
sealed **traces**, not model weights; it cannot time paired inference.

The Mac and WSL forecast bytes matched (SHA-256
`8bcd71fe95fcb989907d9f0c1d70e523c0c8547f94ec0b315f24e347ac5db729`).
After the Marian clock closed, WSL ran `scripts/granite_pair_fixture.py
INVENTORY ORIGINAL_RTN_PACK SCRATCH` on **layer 0, expert 0 only**. Eight
real inventory-bound stage images formed a temporary 1,933,312 B file,
SHA-256 `0d316ed2d2e3e5c2080a7fa99cada57cb07428e3224ea0fc0c755233a77db216`.
A single buffered pread per nonempty request recovered and authenticated
both projections for W2/W4/W6/W8. W6→W8 read 458,752 B at offset
1,474,560. Each wholly absent tail yielded the last complete paired prefix;
unit tests additionally reject partial pairs and hashes that don't match.
No original file changed, no new model/data or persistent full pack. This
fixture assumes a verified resident parent; it isn't a CUDA, O_DIRECT,
working-set or throughput result. Fixture report SHA-256
`69e4f913aa696e058dc0c30b1eb0732906ce64b846f559637abdf66663955044`;
both raw JSON results are alongside the Marian clock in WSL
`wmt-study/policy-clock-v1`. Next: measure a bounded native staging strategy
and require parity and no OOM before comparing clocks.

## Native admission (prospective)

Use HQGP1 only in an opt-in worker; produce 768 immutable layout-only
files from the existing pinned 6,144 stage files, reopen all outputs.
After routing, run **both** projections of one selected expert before the
next, in ascending expert ID; preserve the accumulation order. Use one
aligned expert window, not an eight-expert host bank. Require real
`O_DIRECT` full-prefix/suffix/fallback/corrupt-parent controls, then the
same two prompt-only waves at 224/288 and 384/320 MiB in fresh no-swap
scopes on GPU 0. Do not mount old scores, reference routes, original stage
pack or unused weights into the worker. The shared bank and active KV
remain device-resident. On a failure preserve the attempt, no relaxed cap.

Compare all warm-ups and scored histories, complete output score bytes
and ordered routers to the pinned, already oracle-qualified self-fed
worker. Require every expert, depth, prior, file and H2D record after
accounting for the changed traversal, and the real per-token open/read
counts, bytes and offsets predicted by the paired geometry. Report host
and tracked-GPU peaks and any OOM. Admit a budget only on both waves;
if one fails, do not pool its partial output or time the new engine.
This is qualification, not the independently counterbalanced speed test.
